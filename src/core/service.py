"""Domain-neutral core service: feedback, review, dataset freeze, activation & rollback."""

from __future__ import annotations

import json
from typing import Any

from .db import Database
from .schemas import (
    ActivationRecord,
    DatasetFreeze,
    FeedbackIntent,
    FeedbackRecord,
    PreferencePair,
    ReviewState,
    stable_hash,
    utc_now,
)


def classify_feedback_intent(raw_text: str, vote: str | None = None, explicit_intent: FeedbackIntent | None = None) -> FeedbackIntent:
    """Distinguish conversational questions, acknowledgements, observations, and corrections."""
    if explicit_intent is not None:
        return explicit_intent
    if vote in {"like", "dislike"} and not raw_text.strip():
        return vote  # type: ignore[return-value]
    text = raw_text.strip().lower()
    if text.endswith("?") or text.startswith(("could ", "is ", "what ", "why ", "how ", "can ", "should ")):
        return "question"
    if any(text.startswith(p) for p in ("i will check", "i'll check", "noted", "ok", "thanks", "thank you", "got it")):
        return "acknowledgement"
    if any(p in text for p in ("i inspected", "visually checked", "measured physically", "external observation")):
        return "observation"
    if vote == "like":
        return "like"
    if vote == "dislike" and not text:
        return "dislike"
    return "correction"


class CoreService:
    def __init__(self, db: Database):
        self.db = db

    def record_feedback(
        self,
        *,
        response_id: str,
        raw_text: str,
        vote: str | None = None,
        explicit_intent: FeedbackIntent | None = None,
        pseudonymous_reviewer: str = "local-operator",
        reviewer_expertise: str = "operator",
        consent_scope: bool = False,
        origin: str = "human",
        idempotency_key: str | None = None,
        evidence_supported: bool | None = None,
        rationale: str = "",
    ) -> FeedbackRecord:
        intent = classify_feedback_intent(raw_text, vote, explicit_intent)
        # Likes, dislikes without correction, questions, acknowledgements never enter training directly.
        review_state: ReviewState = "pending"
        if intent in {"like", "dislike", "question", "acknowledgement"}:
            review_state = "abstained"

        rec = FeedbackRecord(
            response_id=response_id,
            raw_text=raw_text,
            vote=vote,
            pseudonymous_reviewer=pseudonymous_reviewer,
            reviewer_expertise=reviewer_expertise,  # type: ignore[arg-type]
            consent_scope=consent_scope,
            intent=intent,
            origin=origin,  # type: ignore[arg-type]
            review_state=review_state,
            rationale=rationale,
            evidence_supported=evidence_supported,
        )
        with self.db.transaction() as conn:
            if idempotency_key:
                existing = conn.execute("SELECT * FROM feedback WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
                if existing:
                    return FeedbackRecord(
                        id=existing["id"],
                        schema_version=existing["schema_version"],
                        response_id=existing["response_id"],
                        raw_text=existing["raw_text"],
                        vote=existing["vote"],
                        pseudonymous_reviewer=existing["pseudonymous_reviewer"],
                        reviewer_expertise=existing["reviewer_expertise"],
                        consent_scope=bool(existing["consent_scope"]),
                        intent=existing["intent"],
                        origin=existing["origin"],
                        review_state=existing["review_state"],
                        rationale=existing["rationale"],
                        evidence_supported=None if existing["evidence_supported"] is None else bool(existing["evidence_supported"]),
                        created_at=existing["created_at"],
                    )
            conn.execute(
                """
                INSERT INTO feedback (
                    id, schema_version, idempotency_key, response_id, raw_text, vote,
                    pseudonymous_reviewer, reviewer_expertise, consent_scope, intent,
                    origin, review_state, rationale, evidence_supported, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.id,
                    rec.schema_version,
                    idempotency_key,
                    rec.response_id,
                    rec.raw_text,
                    rec.vote,
                    rec.pseudonymous_reviewer,
                    rec.reviewer_expertise,
                    1 if rec.consent_scope else 0,
                    rec.intent,
                    rec.origin,
                    rec.review_state,
                    rec.rationale,
                    None if rec.evidence_supported is None else (1 if rec.evidence_supported else 0),
                    rec.created_at,
                ),
            )
        return rec

    def review_feedback(
        self,
        *,
        feedback_id: str,
        decision: ReviewState,
        reviewer: str,
        reviewer_expertise: str,
        rationale: str,
        evidence_links: list[str] | None = None,
    ) -> dict[str, Any]:
        """Append-only review decision updating feedback review_state."""
        dec_id = f"rev_{stable_hash({'fb': feedback_id, 't': utc_now(), 'd': decision})[:16]}"
        with self.db.transaction() as conn:
            fb = conn.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,)).fetchone()
            if not fb:
                raise KeyError(f"Feedback {feedback_id} not found")
            prev = conn.execute(
                "SELECT id FROM review_decisions WHERE feedback_id = ? ORDER BY created_at DESC LIMIT 1",
                (feedback_id,),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO review_decisions (
                    id, feedback_id, decision, reviewer, reviewer_expertise,
                    rationale, evidence_links_json, supersedes_decision_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dec_id,
                    feedback_id,
                    decision,
                    reviewer,
                    reviewer_expertise,
                    rationale,
                    json.dumps(evidence_links or []),
                    prev["id"] if prev else None,
                    utc_now(),
                ),
            )
            conn.execute(
                "UPDATE feedback SET review_state = ?, rationale = ? WHERE id = ?",
                (decision, rationale, feedback_id),
            )
        return {"decision_id": dec_id, "feedback_id": feedback_id, "decision": decision}

    def create_preference_pair_from_correction(
        self,
        *,
        feedback_id: str,
        preferred_text: str,
        group_id: str,
        split: str = "train",
        reviewer: str = "local-reviewer",
    ) -> PreferencePair:
        """Create a preference pair only if feedback is approved, consented, and not disputed/rejected (P07)."""
        with self.db.transaction() as conn:
            fb = conn.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,)).fetchone()
            if not fb:
                raise KeyError(f"Feedback {feedback_id} not found")
            if fb["intent"] not in {"correction", "observation"}:
                raise ValueError(f"Intent '{fb['intent']}' cannot create a preference pair (P06)")
            if fb["review_state"] != "approved":
                raise ValueError(f"Feedback must be 'approved' before pair creation (got '{fb['review_state']}') (P07)")
            if fb["consent_scope"] != 1:
                raise ValueError("Unconsented feedback cannot enter training pairs (P07)")
            if fb["evidence_supported"] == 0:
                raise ValueError("Unsupported feedback cannot enter training pairs (P07)")

            rsp = conn.execute("SELECT * FROM responses WHERE id = ?", (fb["response_id"],)).fetchone()
            if not rsp:
                raise KeyError(f"Response {fb['response_id']} not found")

            content_hash = stable_hash(
                {
                    "prompt_hash": rsp["prompt_hash"],
                    "preferred_text": preferred_text.strip(),
                    "rejected_text": rsp["raw_output"].strip(),
                }
            )
            pair = PreferencePair(
                prompt_hash=rsp["prompt_hash"],
                rendered_prompt=rsp["rendered_input"],
                preferred_text=preferred_text.strip(),
                rejected_text=rsp["raw_output"].strip(),
                rejected_response_id=rsp["id"],
                feedback_ids=[feedback_id],
                origin=fb["origin"],
                group_id=group_id,
                split=split,  # type: ignore[arg-type]
                eligible=(split != "test"),
                reviewer=reviewer,
                content_hash=content_hash,
            )
            conn.execute(
                """
                INSERT INTO preference_pairs (
                    id, schema_version, prompt_hash, rendered_prompt, preferred_text, rejected_text,
                    preferred_response_id, rejected_response_id, feedback_ids_json, origin,
                    group_id, split, eligible, reviewer, content_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pair.id,
                    pair.schema_version,
                    pair.prompt_hash,
                    pair.rendered_prompt,
                    pair.preferred_text,
                    pair.rejected_text,
                    pair.preferred_response_id,
                    pair.rejected_response_id,
                    json.dumps(pair.feedback_ids),
                    pair.origin,
                    pair.group_id,
                    pair.split,
                    1 if pair.eligible else 0,
                    pair.reviewer,
                    pair.content_hash,
                    pair.created_at,
                ),
            )
        return pair

    def freeze_dataset(self, *, name: str, pair_ids: list[str], preprocessing_version: str = "1.0") -> DatasetFreeze:
        """Validate provenance, eligibility, and disjoint groups before freezing (P07, T05)."""
        if not pair_ids:
            raise ValueError("Cannot freeze an empty dataset")
        with self.db.transaction() as conn:
            placeholders = ",".join("?" for _ in pair_ids)
            rows = conn.execute(
                f"SELECT id, split, eligible, group_id FROM preference_pairs WHERE id IN ({placeholders})",
                pair_ids,
            ).fetchall()
            if len(rows) != len(set(pair_ids)):
                raise ValueError("Missing or duplicate pair IDs in freeze request")

            split_groups: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set(), "demo": set()}
            split_counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0, "demo": 0}
            for r in rows:
                if r["eligible"] != 1:
                    raise ValueError(f"Ineligible pair {r['id']} cannot be frozen")
                if r["split"] == "test":
                    raise ValueError(f"Held-out test pair {r['id']} cannot be exported into training freeze")
                split_counts[r["split"]] += 1
                split_groups[r["split"]].add(r["group_id"])

            if split_groups["train"] & split_groups["validation"]:
                raise ValueError("Group leakage detected between train and validation splits")

            digest = self.db.compute_freeze_digest(pair_ids, split_counts, preprocessing_version)
            freeze = DatasetFreeze(
                name=name,
                pair_ids=sorted(pair_ids),
                split_manifest=split_counts,
                preprocessing_version=preprocessing_version,
                digest=digest,
            )
            conn.execute(
                """
                INSERT INTO dataset_freezes (
                    id, schema_version, name, pair_ids_json, split_manifest_json,
                    preprocessing_version, digest, frozen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    freeze.id,
                    freeze.schema_version,
                    freeze.name,
                    json.dumps(freeze.pair_ids),
                    json.dumps(freeze.split_manifest),
                    freeze.preprocessing_version,
                    freeze.digest,
                    freeze.frozen_at,
                ),
            )
        return freeze

    def activate_model(
        self,
        *,
        candidate_id: str,
        actor: str,
        reason: str,
        require_validation: bool = True,
    ) -> ActivationRecord:
        """Explicitly activate a validated candidate model, preserving rollback target (P11)."""
        with self.db.transaction() as conn:
            cand = conn.execute("SELECT * FROM models WHERE id = ?", (candidate_id,)).fetchone()
            if not cand:
                raise KeyError(f"Model {candidate_id} not found")
            if cand["lifecycle"] in {"rejected", "retired"}:
                raise ValueError(f"Model {candidate_id} is '{cand['lifecycle']}' and cannot be activated")

            val_report = json.loads(cand["validation_report_json"] or "{}")
            if require_validation and not val_report.get("passed", False):
                raise ValueError(f"Candidate {candidate_id} has not passed validation checks (P11)")

            prior = conn.execute("SELECT * FROM models WHERE lifecycle = 'active'").fetchone()
            prior_id = prior["id"] if prior else None

            if prior_id and prior_id != candidate_id:
                conn.execute("UPDATE models SET lifecycle = 'retired' WHERE id = ?", (prior_id,))
            conn.execute(
                "UPDATE models SET lifecycle = 'active', activated_at = ? WHERE id = ?",
                (utc_now(), candidate_id),
            )
            act = ActivationRecord(
                prior_version=prior_id,
                candidate_version=candidate_id,
                validation_report=val_report,
                actor=actor,
                reason=reason,
                rollback_target=prior_id,
            )
            conn.execute(
                """
                INSERT INTO activations (
                    id, schema_version, prior_version, candidate_version,
                    validation_report_json, actor, reason, rollback_target, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    act.id,
                    act.schema_version,
                    act.prior_version,
                    act.candidate_version,
                    json.dumps(act.validation_report),
                    act.actor,
                    act.reason,
                    act.rollback_target,
                    act.timestamp,
                ),
            )
        return act

    def rollback_model(self, *, actor: str, reason: str) -> ActivationRecord:
        """Restore the previous verified version (P11, T09)."""
        with self.db.transaction() as conn:
            active = conn.execute("SELECT * FROM models WHERE lifecycle = 'active'").fetchone()
            last_act = conn.execute(
                "SELECT * FROM activations ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()
            target_id = last_act["rollback_target"] if last_act and last_act["rollback_target"] else None
            if not target_id:
                raise ValueError("No rollback target available")
            target = conn.execute("SELECT * FROM models WHERE id = ?", (target_id,)).fetchone()
            if not target:
                raise KeyError(f"Rollback target {target_id} missing")

            if active and active["id"] != target_id:
                conn.execute("UPDATE models SET lifecycle = 'retired' WHERE id = ?", (active["id"],))
            conn.execute(
                "UPDATE models SET lifecycle = 'active', activated_at = ? WHERE id = ?",
                (utc_now(), target_id),
            )
            act = ActivationRecord(
                prior_version=active["id"] if active else None,
                candidate_version=target_id,
                validation_report={"rollback": True},
                actor=actor,
                reason=reason,
                rollback_target=active["id"] if active else None,
            )
            conn.execute(
                """
                INSERT INTO activations (
                    id, schema_version, prior_version, candidate_version,
                    validation_report_json, actor, reason, rollback_target, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    act.id,
                    act.schema_version,
                    act.prior_version,
                    act.candidate_version,
                    json.dumps(act.validation_report),
                    act.actor,
                    act.reason,
                    act.rollback_target,
                    act.timestamp,
                ),
            )
        return act
