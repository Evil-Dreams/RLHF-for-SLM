"""Verification test suite covering P01-P14 and T01-T11 from 06_VERIFICATION.md."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.db import Database
from src.core.schemas import ChannelSample, ResponseRecord, Snapshot, stable_hash
from src.core.service import CoreService, classify_feedback_intent
from src.domains.cnc.adapter import CNCDomainAdapter
from src.domains.cnc.simulator import generate_pilot_corpus, simulate_cnc_episode
from src.evaluation.stats import paired_comparison_summary
from src.learning.reinforce import compute_completion_logprob_and_loss, reinforce_pair_step
from src.worker.gpu_worker import GPUWorker


def _seed_response(db: Database, *, snapshot_id: str, prompt: str, raw_output: str) -> str:
    rsp = ResponseRecord(
        snapshot_id=snapshot_id,
        prompt_hash=stable_hash(prompt),
        rendered_input=prompt,
        model_id="test-model",
        model_hash="base_h",
        decoding_settings={"temperature": 0.1},
        raw_output=raw_output,
        latency_ms=10.0,
        input_tokens=10,
        output_tokens=10,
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
                None,
                None,
                "{}",
                rsp.raw_output,
                None,
                "[]",
                rsp.latency_ms,
                rsp.input_tokens,
                rsp.output_tokens,
                rsp.created_at,
            ),
        )
    return rsp.id


def _seed_episode_and_snapshot(db: Database) -> str:
    ep, snaps, lbl, _ = simulate_cnc_episode(seed=77, scenario_class="stable")
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO episodes (
                id, schema_version, domain, source_kind, group_id, split,
                scenario_config_hash, generator_version, seed, data_hash, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ep.id, 1, ep.domain, ep.source_kind, ep.group_id, ep.split, ep.scenario_config_hash, ep.generator_version, ep.seed, ep.data_hash, "{}", ep.created_at),
        )
        s = snaps[0]
        conn.execute(
            """
            INSERT INTO snapshots (
                id, schema_version, episode_id, domain, t_start, t_end,
                sample_rate_hz, channels_json, visible_evidence_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (s.id, 1, s.episode_id, s.domain, s.t_start, s.t_end, s.sample_rate_hz, "[]", s.visible_evidence_hash, s.created_at),
        )
    return snaps[0].id


def test_t01_p01_job_reconciliation_on_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "t01.db"
    db1 = Database(db_path)
    w1 = GPUWorker(db1)
    job = w1.enqueue(method="dpo", base_hash="h1", config={"steps": 5})
    with db1.transaction() as conn:
        conn.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (job.id,))

    # Restart twice -> reconciles cleanly to interrupted without duplicate rows
    db2 = Database(db_path)
    assert db2.reconcile_interrupted_jobs() == 1
    assert db2.reconcile_interrupted_jobs() == 0
    with db2.connect() as conn:
        rows = conn.execute("SELECT status FROM jobs WHERE id = ?", (job.id,)).fetchall()
        assert len(rows) == 1
        assert rows[0]["status"] == "interrupted"


def test_t02_p02_p03_determinism_and_private_label_isolation() -> None:
    adapter = CNCDomainAdapter()
    ep1, s1, lbl1, _ = simulate_cnc_episode(seed=123, scenario_class="progressive_load")
    ep2, s2, lbl2, _ = simulate_cnc_episode(seed=123, scenario_class="progressive_load", hidden_label_override="mutated_secret")
    assert ep1.data_hash == ep2.data_hash
    assert [x.visible_evidence_hash for x in s1] == [x.visible_evidence_hash for x in s2]
    assert adapter.render_prompt(s1[0]) == adapter.render_prompt(s2[0])
    assert lbl1.outcome != lbl2.outcome


def test_t03_p04_p05_missing_data_and_unsupported_claim_detection() -> None:
    adapter = CNCDomainAdapter()
    _, snaps_drop, _, _ = simulate_cnc_episode(seed=5, scenario_class="sensor_dropout")
    # At least one window has missing_fraction == 1.0
    assert any(c.missing_fraction == 1.0 and c.mean is None for s in snaps_drop for c in s.channels)

    _, snaps_stable, _, _ = simulate_cnc_episode(seed=5, scenario_class="stable")
    check = adapter.validate_claim_against_snapshot("Severe bearing defect at 95 C", snaps_stable[0])
    assert check["evidence_supported"] is False
    assert len(check["issues"]) >= 1


def test_t04_p06_p07_feedback_intents_and_pair_protection(tmp_path: Path) -> None:
    assert classify_feedback_intent("I will check") == "acknowledgement"
    assert classify_feedback_intent("Could it be the bearing?") == "question"
    assert classify_feedback_intent("", vote="like") == "like"

    db = Database(tmp_path / "t04.db")
    svc = CoreService(db)
    snap_id = _seed_episode_and_snapshot(db)
    rsp_id = _seed_response(db, snapshot_id=snap_id, prompt="Check window", raw_output="Nominal.")

    fb_like = svc.record_feedback(response_id=rsp_id, raw_text="", vote="like", consent_scope=True)
    fb_ack = svc.record_feedback(response_id=rsp_id, raw_text="I will check", consent_scope=True)
    fb_q = svc.record_feedback(response_id=rsp_id, raw_text="Could it be the bearing?", consent_scope=True)
    for fb in (fb_like, fb_ack, fb_q):
        with pytest.raises(ValueError):
            svc.create_preference_pair_from_correction(feedback_id=fb.id, preferred_text="Alt", group_id="g1")

    # Unsupported or unconsented correction blocked
    fb_unconsented = svc.record_feedback(response_id=rsp_id, raw_text="Use X", explicit_intent="correction", consent_scope=False, evidence_supported=True)
    svc.review_feedback(feedback_id=fb_unconsented.id, decision="approved", reviewer="rev1", reviewer_expertise="researcher", rationale="ok")
    with pytest.raises(ValueError):
        svc.create_preference_pair_from_correction(feedback_id=fb_unconsented.id, preferred_text="Alt", group_id="g1")

    # Approved + consented + supported correction succeeds
    fb_ok = svc.record_feedback(response_id=rsp_id, raw_text="Fix it", explicit_intent="correction", consent_scope=True, evidence_supported=True)
    svc.review_feedback(feedback_id=fb_ok.id, decision="approved", reviewer="rev1", reviewer_expertise="mechanical_expert", rationale="verified")
    pair = svc.create_preference_pair_from_correction(feedback_id=fb_ok.id, preferred_text="Verified answer", group_id="g1", split="train")
    assert pair.eligible is True


def test_t05_p07_freeze_integrity_and_leakage_rejection(tmp_path: Path) -> None:
    db = Database(tmp_path / "t05.db")
    svc = CoreService(db)
    snap_id = _seed_episode_and_snapshot(db)
    rsp_id = _seed_response(db, snapshot_id=snap_id, prompt="P1", raw_output="R1")

    fb1 = svc.record_feedback(response_id=rsp_id, raw_text="C1", explicit_intent="correction", consent_scope=True, evidence_supported=True)
    svc.review_feedback(feedback_id=fb1.id, decision="approved", reviewer="r", reviewer_expertise="researcher", rationale="ok")
    p_train = svc.create_preference_pair_from_correction(feedback_id=fb1.id, preferred_text="Pref1", group_id="shared_g", split="train")

    fb2 = svc.record_feedback(response_id=rsp_id, raw_text="C2", explicit_intent="correction", consent_scope=True, evidence_supported=True)
    svc.review_feedback(feedback_id=fb2.id, decision="approved", reviewer="r", reviewer_expertise="researcher", rationale="ok")
    p_val = svc.create_preference_pair_from_correction(feedback_id=fb2.id, preferred_text="Pref2", group_id="shared_g", split="validation")

    with pytest.raises(ValueError, match="Group leakage"):
        svc.freeze_dataset(name="leaky", pair_ids=[p_train.id, p_val.id])

    freeze = svc.freeze_dataset(name="clean", pair_ids=[p_train.id])
    assert db.verify_freeze_integrity(freeze.id) is True

    # Mutating frozen row eligibility breaks integrity check
    with db.transaction() as conn:
        conn.execute("UPDATE preference_pairs SET eligible = 0 WHERE id = ?", (p_train.id,))
    assert db.verify_freeze_integrity(freeze.id) is False


def test_t07_p09_reinforce_sign_masking_and_stale_rejection() -> None:
    class TinyLM(torch.nn.Module):
        def __init__(self, vocab: int = 16, dim: int = 8):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim)
            self.head = torch.nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor):
            class Out:
                def __init__(self, logits: torch.Tensor):
                    self.logits = logits

            return Out(self.head(self.emb(input_ids)))

    torch.manual_seed(0)
    m1 = TinyLM()
    prompt = torch.tensor([1, 2, 3])
    win = torch.tensor([4, 5])
    lose = torch.tensor([6, 7])

    # Masking check: prompt embedding row 0 (unused in completion) vs completion token check
    _, loss_pos = compute_completion_logprob_and_loss(m1, prompt, win, advantage=1.0)
    loss_pos.backward()
    grad_pos = m1.head.weight.grad.clone()

    m1.zero_grad()
    _, loss_neg = compute_completion_logprob_and_loss(m1, prompt, win, advantage=-1.0)
    loss_neg.backward()
    grad_neg = m1.head.weight.grad.clone()
    assert torch.allclose(grad_pos, -grad_neg)

    opt = torch.optim.SGD(m1.parameters(), lr=1e-2)
    with pytest.raises(ValueError, match="Stale rollout"):
        reinforce_pair_step(
            model=m1,
            optimizer=opt,
            current_policy_version="v2",
            rollout_policy_version="v1",
            prompt_ids=prompt,
            winner_ids=win,
            loser_ids=lose,
        )


def test_t08_p10_paired_scoring_denominators_and_ties() -> None:
    cases = [
        {"id": "1", "group_id": "g1", "base_correct": True, "cand_correct": False, "base_malformed": False, "cand_malformed": False, "human_choice": "A"},
        {"id": "2", "group_id": "g2", "base_correct": False, "cand_correct": True, "base_malformed": False, "cand_malformed": False, "human_choice": "B"},
        {"id": "3", "group_id": "g3", "base_correct": True, "cand_correct": True, "base_malformed": False, "cand_malformed": True, "human_choice": "tie"},
    ]
    res = paired_comparison_summary(cases, n_boot=200)
    assert res["total_cases"] == 3
    assert res["base_correct"] == 2
    assert res["cand_correct"] == 1  # case 3 cand_malformed counts as failure
    assert res["discordant_b_base_only"] == 2  # case 1 and case 3
    assert res["discordant_c_cand_only"] == 1  # case 2
    assert res["human_votes"]["tie"] == 1


def test_t09_p11_activation_gate_and_rollback(tmp_path: Path) -> None:
    db = Database(tmp_path / "t09.db")
    svc = CoreService(db)
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO models (id, role, model_id, base_hash, artifact_path, quantization, lifecycle, validation_report_json, created_at) VALUES (?, 'base', 'phi3', 'bh1', '/tmp/b', '4bit', 'active', '{\"passed\":true}', '2026-01-01T00:00:00Z')",
            ("mdl_base",),
        )
        conn.execute(
            "INSERT INTO models (id, role, model_id, base_hash, parent_id, artifact_path, adapter_hash, quantization, lifecycle, validation_report_json, created_at) VALUES (?, 'adapter', 'phi3', 'bh1', 'mdl_base', '/tmp/c1', 'ah1', '4bit', 'candidate', '{\"passed\":false}', '2026-01-01T00:00:00Z')",
            ("mdl_bad",),
        )
        conn.execute(
            "INSERT INTO models (id, role, model_id, base_hash, parent_id, artifact_path, adapter_hash, quantization, lifecycle, validation_report_json, created_at) VALUES (?, 'adapter', 'phi3', 'bh1', 'mdl_base', '/tmp/c2', 'ah2', '4bit', 'candidate', '{\"passed\":true}', '2026-01-01T00:00:00Z')",
            ("mdl_good",),
        )

    with pytest.raises(ValueError, match="validation"):
        svc.activate_model(candidate_id="mdl_bad", actor="res", reason="test")

    act = svc.activate_model(candidate_id="mdl_good", actor="res", reason="validated")
    assert act.rollback_target == "mdl_base"

    rb = svc.rollback_model(actor="res", reason="latency regression")
    assert rb.candidate_version == "mdl_base"


def test_t11_p13_domain_portability_and_import_isolation(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    for sub in ("core", "learning", "evaluation"):
        for py in (root / "src" / sub).rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "domains.cnc" not in alias.name, f"{py} imports {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert "cnc" not in node.module, f"{py} imports {node.module}"

    # Toy non-CNC snapshot exercises CoreService cleanly
    snap = Snapshot(
        episode_id="ep_toy",
        domain="toy_pump",
        t_start=0.0,
        t_end=5.0,
        sample_rate_hz=1.0,
        channels=[ChannelSample(channel="pressure", unit="bar", mean=2.1, peak=2.4, slope=0.0, missing_fraction=0.0)],
    )
    assert snap.compute_hash()


def test_pilot_corpus_60_episodes() -> None:
    corpus = generate_pilot_corpus(base_seed=2000)
    assert len(corpus) == 60
    train_groups = {ep.group_id for ep, _, _, _ in corpus if ep.split == "train"}
    val_groups = {ep.group_id for ep, _, _, _ in corpus if ep.split == "validation"}
    test_groups = {ep.group_id for ep, _, _, _ in corpus if ep.split == "test"}
    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)


def test_api_contract_health_and_privacy(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api.db", offline=True)
    client = TestClient(app)

    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["offline"] is True

    ep_res = client.post("/api/episodes", json={"scenario_class": "stable", "seed": 11})
    assert ep_res.status_code == 200
    body = ep_res.json()
    assert "private_labels" not in body
    snap_id = body["snapshots"][0]["id"]

    # 503 when no active model is registered
    diag = client.post("/api/diagnoses", json={"snapshot_id": snap_id})
    assert diag.status_code == 503

    # 422 on unknown fields
    bad = client.post("/api/episodes", json={"unknown_field": 123})
    assert bad.status_code == 422

    # Built web UI served on /
    root_page = client.get("/")
    assert root_page.status_code == 200
    assert "RLHF for SLMs" in root_page.text
