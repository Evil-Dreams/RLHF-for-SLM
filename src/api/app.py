"""FastAPI v1 application with SSE stream, strict error codes (409/422/503), and single-origin UI mount."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from ..core.db import Database
from ..core.schemas import (
    EvidenceCitation,
    FeedbackIntent,
    ResponseRecord,
    ReviewState,
    new_id,
    stable_hash,
)
from ..core.service import CoreService
from ..domains.cnc.adapter import CNCDomainAdapter
from ..domains.cnc.simulator import simulate_cnc_episode
from ..runtime.local_runtime import LocalModelRuntime, parse_diagnosis_json
from ..worker.gpu_worker import GPUWorker


class StrictPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateEpisodeReq(StrictPayload):
    domain: Literal["cnc"] = "cnc"
    scenario_class: str = "stable"
    seed: int = 42
    split: Literal["train", "validation", "test", "demo"] = "demo"
    family: str = "family_a"


class EpisodeEventReq(StrictPayload):
    action: Literal["pause", "resume", "inject_fault"]
    scenario_class: str | None = None
    severity: float = 1.0


class DiagnosisReq(StrictPayload):
    snapshot_id: str
    question: str | None = None
    max_new_tokens: int = 220
    temperature: float = 0.1
    seed: int = 42


class FeedbackReq(StrictPayload):
    response_id: str
    raw_text: str = ""
    vote: Literal["like", "dislike"] | None = None
    explicit_intent: FeedbackIntent | None = None
    pseudonymous_reviewer: str = "local-operator"
    reviewer_expertise: Literal["student", "operator", "mechanical_expert", "researcher"] = "operator"
    consent_scope: bool = False
    idempotency_key: str | None = None


class ReviewReq(StrictPayload):
    feedback_id: str
    decision: ReviewState
    reviewer: str = "local-reviewer"
    reviewer_expertise: Literal["student", "operator", "mechanical_expert", "researcher"] = "researcher"
    rationale: str = ""
    evidence_links: list[str] = []
    preferred_text: str | None = None
    group_id: str | None = None
    split: Literal["train", "validation", "test", "demo"] = "train"


class FreezeReq(StrictPayload):
    name: str
    pair_ids: list[str]
    preprocessing_version: str = "1.0"


class JobReq(StrictPayload):
    method: Literal["sft", "dpo", "reinforce", "evaluate"]
    base_hash: str
    dataset_version: str | None = None
    config: dict[str, Any] = {}


class ActivateReq(StrictPayload):
    actor: str = "local-researcher"
    reason: str
    require_validation: bool = True


class RollbackReq(StrictPayload):
    actor: str = "local-researcher"
    reason: str


def create_app(
    *,
    db_path: Path | None = None,
    offline: bool = True,
    web_dist_dir: Path | None = None,
) -> FastAPI:
    root = Path(__file__).resolve().parents[2]
    resolved_db = db_path or (root / "local" / "rlhf_slm.db")
    db = Database(resolved_db)
    service = CoreService(db)
    worker = GPUWorker(db)
    runtime = LocalModelRuntime(offline=offline)
    cnc_adapter = CNCDomainAdapter()

    app = FastAPI(title="RLHF for SLMs Research API", version="0.1.0")
    app.state.db = db
    app.state.service = service
    app.state.worker = worker
    app.state.runtime = runtime
    app.state.episode_streams: dict[str, dict[str, Any]] = {}

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        with db.connect() as conn:
            active_model = conn.execute("SELECT id, model_id, adapter_hash, lifecycle FROM models WHERE lifecycle = 'active'").fetchone()
            running_jobs = conn.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('running', 'cancelling')").fetchone()[0]
        return {
            "status": "ok",
            "offline": offline,
            "db_ready": resolved_db.exists(),
            "model_loaded": runtime.is_loaded,
            "active_model": dict(active_model) if active_model else None,
            "gpu_lease_busy": running_jobs > 0,
            "last_error": None,
        }

    @app.post("/api/episodes")
    def create_episode(req: CreateEpisodeReq) -> dict[str, Any]:
        ep, snaps, lbl, sim_data = simulate_cnc_episode(
            seed=req.seed,
            scenario_class=req.scenario_class,
            split=req.split,
            family=req.family,
        )
        with db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO episodes (
                    id, schema_version, domain, source_kind, group_id, split,
                    scenario_config_hash, generator_version, seed, data_hash, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ep.id,
                    ep.schema_version,
                    ep.domain,
                    ep.source_kind,
                    ep.group_id,
                    ep.split,
                    ep.scenario_config_hash,
                    ep.generator_version,
                    ep.seed,
                    ep.data_hash,
                    json.dumps(sim_data),
                    ep.created_at,
                ),
            )
            for s in snaps:
                conn.execute(
                    """
                    INSERT INTO snapshots (
                        id, schema_version, episode_id, domain, t_start, t_end,
                        sample_rate_hz, channels_json, visible_evidence_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        s.id,
                        s.schema_version,
                        s.episode_id,
                        s.domain,
                        s.t_start,
                        s.t_end,
                        s.sample_rate_hz,
                        json.dumps([c.model_dump() for c in s.channels]),
                        s.visible_evidence_hash,
                        s.created_at,
                    ),
                )
            conn.execute(
                """
                INSERT INTO private_labels (
                    id, schema_version, episode_id, outcome, observable_state,
                    evaluator_version, eligible_for_eval, uncertainty_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lbl.id,
                    lbl.schema_version,
                    lbl.episode_id,
                    lbl.outcome,
                    lbl.observable_state,
                    lbl.evaluator_version,
                    1 if lbl.eligible_for_eval else 0,
                    lbl.uncertainty_reason,
                    lbl.created_at,
                ),
            )
        app.state.episode_streams[ep.id] = {"paused": False, "scenario_class": req.scenario_class}
        # Never return private_labels in operator endpoint!
        return {
            "episode_id": ep.id,
            "data_hash": ep.data_hash,
            "scenario_config_hash": ep.scenario_config_hash,
            "snapshots": [s.model_dump() for s in snaps],
            "telemetry": sim_data["telemetry"],
        }

    @app.post("/api/episodes/{episode_id}/events")
    def episode_event(episode_id: str, req: EpisodeEventReq) -> dict[str, Any]:
        with db.connect() as conn:
            ep = conn.execute("SELECT id FROM episodes WHERE id = ?", (episode_id,)).fetchone()
            if not ep:
                raise HTTPException(status_code=404, detail="Episode not found")
        state = app.state.episode_streams.setdefault(episode_id, {"paused": False})
        if req.action == "pause":
            state["paused"] = True
        elif req.action == "resume":
            state["paused"] = False
        elif req.action == "inject_fault":
            state["injected_fault"] = req.scenario_class
            state["severity"] = req.severity
        return {"episode_id": episode_id, "state": state}

    @app.get("/api/stream")
    async def stream_events() -> StreamingResponse:
        async def event_gen():
            last_seq = 0
            for _ in range(5):
                with db.connect() as conn:
                    rows = conn.execute(
                        "SELECT seq, job_id, status, message, created_at FROM job_events WHERE seq > ? ORDER BY seq ASC",
                        (last_seq,),
                    ).fetchall()
                for r in rows:
                    last_seq = r["seq"]
                    payload = json.dumps(dict(r))
                    yield f"id: {last_seq}\nevent: job_event\ndata: {payload}\n\n"
                await asyncio.sleep(0.2)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/api/diagnoses", status_code=202)
    def enqueue_diagnosis(req: DiagnosisReq) -> dict[str, Any]:
        with db.connect() as conn:
            snap_row = conn.execute("SELECT * FROM snapshots WHERE id = ?", (req.snapshot_id,)).fetchone()
            if not snap_row:
                raise HTTPException(status_code=404, detail="Snapshot not found")
            active = conn.execute("SELECT * FROM models WHERE lifecycle = 'active'").fetchone()
            if not active and not runtime.is_loaded:
                raise HTTPException(status_code=503, detail="No active model registered or loaded")

        from ..core.schemas import ChannelSample, Snapshot

        snap = Snapshot(
            id=snap_row["id"],
            schema_version=snap_row["schema_version"],
            episode_id=snap_row["episode_id"],
            domain=snap_row["domain"],
            t_start=snap_row["t_start"],
            t_end=snap_row["t_end"],
            sample_rate_hz=snap_row["sample_rate_hz"],
            channels=[ChannelSample(**c) for c in json.loads(snap_row["channels_json"])],
            visible_evidence_hash=snap_row["visible_evidence_hash"],
            created_at=snap_row["created_at"],
        )
        rendered = cnc_adapter.render_prompt(snap, req.question)
        prompt_hash = stable_hash(rendered)
        base_hash = active["base_hash"] if active else "loaded"
        job = worker.enqueue(
            method="evaluate",
            base_hash=base_hash,
            config={"snapshot_id": snap.id, "prompt_hash": prompt_hash},
        )

        def _run(progress_cb, is_cancelled):
            progress_cb(0.2, "Loading active model", None)
            if not runtime.is_loaded and active:
                runtime.load(
                    model_path=active["artifact_path"] if active["role"] == "base" else active["model_id"],
                    adapter_path=active["artifact_path"] if active["role"] == "adapter" else None,
                    load_in_4bit=active["quantization"] == "4bit",
                )
            if not runtime.is_loaded:
                raise RuntimeError("Runtime unavailable")
            progress_cb(0.6, "Generating diagnosis", None)
            out = runtime.generate(
                prompt=rendered,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                seed=req.seed,
            )
            parsed = parse_diagnosis_json(out.text)
            citations = [
                EvidenceCitation(
                    channel=c.channel,
                    value=str(c.mean if c.mean is not None else "MISSING"),
                    unit=c.unit,
                    time_range=f"{snap.t_start:.1f}-{snap.t_end:.1f}s",
                )
                for c in snap.channels
            ]
            rsp = ResponseRecord(
                snapshot_id=snap.id,
                prompt_hash=prompt_hash,
                rendered_input=rendered,
                model_id=active["model_id"] if active else out.model_id,
                model_hash=active["base_hash"] if active else "unknown",
                adapter_id=active["id"] if (active and active["role"] == "adapter") else None,
                adapter_hash=active["adapter_hash"] if active else None,
                decoding_settings={"max_new_tokens": req.max_new_tokens, "temperature": req.temperature, "seed": req.seed},
                raw_output=out.text,
                parsed_diagnosis=parsed,
                evidence_citations=citations,
                latency_ms=out.latency_ms,
                input_tokens=out.input_tokens,
                output_tokens=out.output_tokens,
            )
            with db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO responses (
                        id, schema_version, snapshot_id, prompt_hash, rendered_input, model_id,
                        model_hash, adapter_id, adapter_hash, decoding_settings_json, raw_output,
                        parsed_diagnosis_json, evidence_citations_json, latency_ms, input_tokens,
                        output_tokens, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rsp.id,
                        rsp.schema_version,
                        rsp.snapshot_id,
                        rsp.prompt_hash,
                        rsp.rendered_input,
                        rsp.model_id,
                        rsp.model_hash,
                        rsp.adapter_id,
                        rsp.adapter_hash,
                        json.dumps(rsp.decoding_settings),
                        rsp.raw_output,
                        json.dumps(rsp.parsed_diagnosis.model_dump()) if rsp.parsed_diagnosis else None,
                        json.dumps([c.model_dump() for c in rsp.evidence_citations]),
                        rsp.latency_ms,
                        rsp.input_tokens,
                        rsp.output_tokens,
                        rsp.created_at,
                    ),
                )
            return {"response_id": rsp.id, "raw_output": rsp.raw_output, "latency_ms": rsp.latency_ms}

        threading.Thread(target=worker.run_sync, args=(job.id, _run), daemon=True).start()
        return {"job_id": job.id, "status": "queued"}

    @app.post("/api/feedback")
    def submit_feedback(req: FeedbackReq) -> dict[str, Any]:
        with db.connect() as conn:
            rsp = conn.execute("SELECT * FROM responses WHERE id = ?", (req.response_id,)).fetchone()
            if not rsp:
                raise HTTPException(status_code=404, detail="Response not found")
            snap_row = conn.execute("SELECT * FROM snapshots WHERE id = ?", (rsp["snapshot_id"],)).fetchone()
        from ..core.schemas import ChannelSample, Snapshot

        snap = Snapshot(
            id=snap_row["id"],
            schema_version=snap_row["schema_version"],
            episode_id=snap_row["episode_id"],
            domain=snap_row["domain"],
            t_start=snap_row["t_start"],
            t_end=snap_row["t_end"],
            sample_rate_hz=snap_row["sample_rate_hz"],
            channels=[ChannelSample(**c) for c in json.loads(snap_row["channels_json"])],
            visible_evidence_hash=snap_row["visible_evidence_hash"],
            created_at=snap_row["created_at"],
        )
        ev_check = cnc_adapter.validate_claim_against_snapshot(req.raw_text, snap)
        rec = service.record_feedback(
            response_id=req.response_id,
            raw_text=req.raw_text,
            vote=req.vote,
            explicit_intent=req.explicit_intent,
            pseudonymous_reviewer=req.pseudonymous_reviewer,
            reviewer_expertise=req.reviewer_expertise,
            consent_scope=req.consent_scope,
            idempotency_key=req.idempotency_key,
            evidence_supported=ev_check["evidence_supported"],
            rationale="; ".join(ev_check["issues"]),
        )
        return {"feedback": rec.model_dump(), "evidence_check": ev_check}

    @app.post("/api/reviews")
    def submit_review(req: ReviewReq) -> dict[str, Any]:
        try:
            res = service.review_feedback(
                feedback_id=req.feedback_id,
                decision=req.decision,
                reviewer=req.reviewer,
                reviewer_expertise=req.reviewer_expertise,
                rationale=req.rationale,
                evidence_links=req.evidence_links,
            )
            pair_id = None
            if req.decision == "approved" and req.preferred_text:
                pair = service.create_preference_pair_from_correction(
                    feedback_id=req.feedback_id,
                    preferred_text=req.preferred_text,
                    group_id=req.group_id or new_id("grp"),
                    split=req.split,
                    reviewer=req.reviewer,
                )
                pair_id = pair.id
            return {**res, "pair_id": pair_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/datasets/freeze")
    def freeze_dataset(req: FreezeReq) -> dict[str, Any]:
        try:
            freeze = service.freeze_dataset(
                name=req.name,
                pair_ids=req.pair_ids,
                preprocessing_version=req.preprocessing_version,
            )
            return freeze.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/jobs", status_code=202)
    def create_job(req: JobReq) -> dict[str, Any]:
        job = worker.enqueue(
            method=req.method,
            base_hash=req.base_hash,
            dataset_version=req.dataset_version,
            config=req.config,
        )
        return job.model_dump()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        with db.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Job not found")
            events = conn.execute("SELECT * FROM job_events WHERE job_id = ? ORDER BY seq ASC", (job_id,)).fetchall()
        return {"job": dict(row), "events": [dict(e) for e in events]}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            worker.request_cancel(job_id)
            return {"job_id": job_id, "status": "cancelling"}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/evaluations/{eval_id}")
    def get_evaluation(eval_id: str) -> dict[str, Any]:
        with db.connect() as conn:
            row = conn.execute("SELECT * FROM evaluations WHERE id = ? OR run_id = ?", (eval_id, eval_id)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Evaluation not found")
        return dict(row)

    @app.post("/api/models/{model_id}/activate")
    def activate_model(model_id: str, req: ActivateReq) -> dict[str, Any]:
        try:
            act = service.activate_model(
                candidate_id=model_id,
                actor=req.actor,
                reason=req.reason,
                require_validation=req.require_validation,
            )
            return act.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/models/rollback")
    def rollback_model(req: RollbackReq) -> dict[str, Any]:
        try:
            act = service.rollback_model(actor=req.actor, reason=req.reason)
            return act.model_dump()
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/models")
    def list_models() -> list[dict[str, Any]]:
        with db.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()]

    @app.get("/api/feedback")
    def list_feedback() -> list[dict[str, Any]]:
        with db.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM feedback ORDER BY created_at DESC").fetchall()]

    @app.get("/api/pairs")
    def list_pairs() -> list[dict[str, Any]]:
        with db.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM preference_pairs ORDER BY created_at DESC").fetchall()]

    dist_dir = web_dist_dir or (root / "web" / "dist")
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="web_assets")

        @app.get("/", include_in_schema=False)
        def serve_root():
            return FileResponse(dist_dir / "index.html")

    return app


app = create_app(offline=os.environ.get("HF_HUB_OFFLINE", "1") == "1")
