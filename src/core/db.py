"""SQLite persistence with WAL mode, foreign keys, migrations, and job reconciliation."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .schemas import SCHEMA_VERSION, stable_hash, utc_now

_DDL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    domain TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    group_id TEXT NOT NULL,
    split TEXT NOT NULL CHECK(split IN ('train', 'validation', 'test', 'demo')),
    scenario_config_hash TEXT NOT NULL,
    generator_version TEXT NOT NULL,
    seed INTEGER NOT NULL,
    data_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshots (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    episode_id TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    domain TEXT NOT NULL,
    t_start REAL NOT NULL,
    t_end REAL NOT NULL,
    sample_rate_hz REAL NOT NULL,
    channels_json TEXT NOT NULL,
    visible_evidence_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS private_labels (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    episode_id TEXT NOT NULL UNIQUE REFERENCES episodes(id) ON DELETE CASCADE,
    outcome TEXT NOT NULL,
    observable_state TEXT NOT NULL,
    evaluator_version TEXT NOT NULL,
    eligible_for_eval INTEGER NOT NULL CHECK(eligible_for_eval IN (0, 1)),
    uncertainty_reason TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    role TEXT NOT NULL CHECK(role IN ('base', 'adapter')),
    model_id TEXT NOT NULL,
    base_hash TEXT NOT NULL,
    parent_id TEXT REFERENCES models(id),
    artifact_path TEXT NOT NULL,
    adapter_hash TEXT,
    quantization TEXT NOT NULL,
    lifecycle TEXT NOT NULL CHECK(lifecycle IN ('registered', 'candidate', 'active', 'retired', 'rejected')),
    validation_report_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    activated_at TEXT
);

CREATE TABLE IF NOT EXISTS responses (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    snapshot_id TEXT NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
    prompt_hash TEXT NOT NULL,
    rendered_input TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_hash TEXT NOT NULL,
    adapter_id TEXT,
    adapter_hash TEXT,
    decoding_settings_json TEXT NOT NULL,
    raw_output TEXT NOT NULL,
    parsed_diagnosis_json TEXT,
    evidence_citations_json TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    idempotency_key TEXT UNIQUE,
    response_id TEXT NOT NULL REFERENCES responses(id) ON DELETE CASCADE,
    raw_text TEXT NOT NULL,
    vote TEXT,
    pseudonymous_reviewer TEXT NOT NULL,
    reviewer_expertise TEXT NOT NULL,
    consent_scope INTEGER NOT NULL CHECK(consent_scope IN (0, 1)),
    intent TEXT NOT NULL CHECK(intent IN ('question', 'acknowledgement', 'observation', 'correction', 'like', 'dislike')),
    origin TEXT NOT NULL CHECK(origin IN ('human', 'rule', 'simulated')),
    review_state TEXT NOT NULL CHECK(review_state IN ('pending', 'approved', 'rejected', 'abstained', 'disputed')),
    rationale TEXT NOT NULL DEFAULT '',
    evidence_supported INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_decisions (
    id TEXT PRIMARY KEY,
    feedback_id TEXT NOT NULL REFERENCES feedback(id) ON DELETE CASCADE,
    decision TEXT NOT NULL CHECK(decision IN ('approved', 'rejected', 'abstained', 'disputed')),
    reviewer TEXT NOT NULL,
    reviewer_expertise TEXT NOT NULL,
    rationale TEXT NOT NULL,
    evidence_links_json TEXT NOT NULL DEFAULT '[]',
    supersedes_decision_id TEXT REFERENCES review_decisions(id),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preference_pairs (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    prompt_hash TEXT NOT NULL,
    rendered_prompt TEXT NOT NULL,
    preferred_text TEXT NOT NULL,
    rejected_text TEXT NOT NULL,
    preferred_response_id TEXT REFERENCES responses(id),
    rejected_response_id TEXT REFERENCES responses(id),
    feedback_ids_json TEXT NOT NULL,
    origin TEXT NOT NULL CHECK(origin IN ('human', 'rule', 'simulated')),
    group_id TEXT NOT NULL,
    split TEXT NOT NULL CHECK(split IN ('train', 'validation', 'test', 'demo')),
    eligible INTEGER NOT NULL CHECK(eligible IN (0, 1)),
    reviewer TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_freezes (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    name TEXT NOT NULL UNIQUE,
    pair_ids_json TEXT NOT NULL,
    split_manifest_json TEXT NOT NULL,
    preprocessing_version TEXT NOT NULL,
    digest TEXT NOT NULL UNIQUE,
    frozen_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    method TEXT NOT NULL,
    base_hash TEXT NOT NULL,
    parent_hash TEXT,
    dataset_version TEXT,
    config_json TEXT NOT NULL,
    code_revision TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'cancelling', 'completed', 'failed', 'interrupted', 'cancelled')),
    heartbeat_at TEXT NOT NULL,
    pid INTEGER,
    artifact_path TEXT,
    error TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    message TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rollouts (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    policy_version TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    output_token_ids_json TEXT NOT NULL,
    sampling_settings_json TEXT NOT NULL,
    reward_source TEXT NOT NULL,
    reward REAL NOT NULL,
    advantage REAL NOT NULL,
    update_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    dataset_hash TEXT NOT NULL,
    scorer_hash TEXT NOT NULL,
    per_case_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS activations (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    prior_version TEXT,
    candidate_version TEXT NOT NULL REFERENCES models(id),
    validation_report_json TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL,
    rollback_target TEXT,
    timestamp TEXT NOT NULL
);
"""


class Database:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(_DDL)
            existing = conn.execute(
                "SELECT version FROM schema_migrations WHERE version = ?", (SCHEMA_VERSION,)
            ).fetchone()
            if not existing:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, utc_now()),
                )

    def reconcile_interrupted_jobs(self) -> int:
        """Mark stale running/cancelling jobs from a prior process as interrupted (P01)."""
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT id FROM jobs WHERE status IN ('running', 'cancelling')"
            ).fetchall()
            for r in rows:
                conn.execute(
                    "UPDATE jobs SET status = 'interrupted', error = COALESCE(error, 'Process restarted before completion') WHERE id = ?",
                    (r["id"],),
                )
                conn.execute(
                    "INSERT INTO job_events (job_id, status, message, created_at) VALUES (?, 'interrupted', 'Reconciled after process restart', ?)",
                    (r["id"], utc_now()),
                )
            return len(rows)

    def compute_freeze_digest(self, pair_ids: list[str], split_manifest: dict[str, int], preprocessing_version: str = "1.0") -> str:
        return stable_hash(
            {
                "pair_ids": sorted(pair_ids),
                "split_manifest": split_manifest,
                "preprocessing_version": preprocessing_version,
            }
        )

    def verify_freeze_integrity(self, freeze_id: str) -> bool:
        """Verify frozen dataset digest matches current preference_pairs rows (T05)."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM dataset_freezes WHERE id = ?", (freeze_id,)).fetchone()
            if not row:
                return False
            pair_ids = json.loads(row["pair_ids_json"])
            split_manifest = json.loads(row["split_manifest_json"])
            # Also verify every pair still exists, is eligible, and is not test-set leaked
            if not pair_ids:
                return False
            placeholders = ",".join("?" for _ in pair_ids)
            db_pairs = conn.execute(
                f"SELECT id, content_hash, eligible, split FROM preference_pairs WHERE id IN ({placeholders})",
                pair_ids,
            ).fetchall()
            if len(db_pairs) != len(pair_ids):
                return False
            for p in db_pairs:
                if p["eligible"] != 1 or p["split"] == "test":
                    return False
            expected = self.compute_freeze_digest(pair_ids, split_manifest, row["preprocessing_version"])
            return expected == row["digest"]
