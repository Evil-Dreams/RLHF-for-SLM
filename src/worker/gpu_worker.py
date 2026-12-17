"""Exclusive GPU worker ensuring only one GPU job runs at a time with persisted events."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from typing import Any

from ..core.db import Database
from ..core.schemas import JobRecord, utc_now


class GPUWorker:
    def __init__(self, db: Database):
        self.db = db
        self._gpu_lock = threading.Lock()
        self._stop_flags: dict[str, threading.Event] = {}
        self.db.reconcile_interrupted_jobs()

    def enqueue(
        self,
        *,
        method: str,
        base_hash: str,
        config: dict[str, Any],
        dataset_version: str | None = None,
        parent_hash: str | None = None,
    ) -> JobRecord:
        job = JobRecord(
            method=method,  # type: ignore[arg-type]
            base_hash=base_hash,
            parent_hash=parent_hash,
            dataset_version=dataset_version,
            config=config,
            pid=os.getpid(),
        )
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, schema_version, method, base_hash, parent_hash, dataset_version,
                    config_json, code_revision, progress, status, heartbeat_at, pid, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.schema_version,
                    job.method,
                    job.base_hash,
                    job.parent_hash,
                    job.dataset_version,
                    json.dumps(job.config),
                    job.code_revision,
                    0.0,
                    "queued",
                    job.heartbeat_at,
                    job.pid,
                    job.created_at,
                ),
            )
            conn.execute(
                "INSERT INTO job_events (job_id, status, message, created_at) VALUES (?, 'queued', 'Job queued', ?)",
                (job.id, utc_now()),
            )
        return job

    def request_cancel(self, job_id: str) -> None:
        if job_id in self._stop_flags:
            self._stop_flags[job_id].set()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                raise KeyError(f"Job {job_id} not found")
            if row["status"] in {"queued", "running"}:
                new_status = "cancelled" if row["status"] == "queued" else "cancelling"
                conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (new_status, job_id))
                conn.execute(
                    "INSERT INTO job_events (job_id, status, message, created_at) VALUES (?, ?, 'Cancellation requested', ?)",
                    (job_id, new_status, utc_now()),
                )

    def run_sync(
        self,
        job_id: str,
        fn: Callable[[Callable[[float, str, dict[str, Any] | None], None], Callable[[], bool]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Run a job exclusively under the GPU lock with persisted progress and error handling."""
        stop_event = threading.Event()
        self._stop_flags[job_id] = stop_event

        def update_progress(progress: float, message: str, metrics: dict[str, Any] | None = None) -> None:
            with self.db.transaction() as conn:
                conn.execute(
                    "UPDATE jobs SET progress = ?, heartbeat_at = ? WHERE id = ?",
                    (progress, utc_now(), job_id),
                )
                conn.execute(
                    "INSERT INTO job_events (job_id, status, message, metrics_json, created_at) VALUES (?, 'running', ?, ?, ?)",
                    (job_id, message, json.dumps(metrics or {}), utc_now()),
                )

        def is_cancelled() -> bool:
            return stop_event.is_set()

        with self._gpu_lock:
            with self.db.transaction() as conn:
                row = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if row and row["status"] == "cancelled":
                    return {"status": "cancelled"}
                conn.execute(
                    "UPDATE jobs SET status = 'running', heartbeat_at = ?, pid = ? WHERE id = ?",
                    (utc_now(), os.getpid(), job_id),
                )
                conn.execute(
                    "INSERT INTO job_events (job_id, status, message, created_at) VALUES (?, 'running', 'Worker acquired GPU lease', ?)",
                    (job_id, utc_now()),
                )
            try:
                result = fn(update_progress, is_cancelled)
                final_status = "cancelled" if is_cancelled() else "completed"
                with self.db.transaction() as conn:
                    conn.execute(
                        "UPDATE jobs SET status = ?, progress = 1.0, artifact_path = ?, heartbeat_at = ? WHERE id = ?",
                        (final_status, result.get("artifact_path"), utc_now(), job_id),
                    )
                    conn.execute(
                        "INSERT INTO job_events (job_id, status, message, metrics_json, created_at) VALUES (?, ?, 'Job finished', ?, ?)",
                        (job_id, final_status, json.dumps(result), utc_now()),
                    )
                return result
            except Exception as exc:
                with self.db.transaction() as conn:
                    conn.execute(
                        "UPDATE jobs SET status = 'failed', error = ?, heartbeat_at = ? WHERE id = ?",
                        (str(exc), utc_now(), job_id),
                    )
                    conn.execute(
                        "INSERT INTO job_events (job_id, status, message, created_at) VALUES (?, 'failed', ?, ?)",
                        (job_id, str(exc), utc_now()),
                    )
                raise
            finally:
                self._stop_flags.pop(job_id, None)
