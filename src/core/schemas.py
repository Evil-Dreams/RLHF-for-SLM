"""Typed Pydantic schemas with immutable IDs, UTC timestamps, and schema versioning."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def stable_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class ChannelSample(StrictModel):
    channel: str
    unit: str
    mean: float | None
    peak: float | None
    slope: float | None
    missing_fraction: float


class Snapshot(StrictModel):
    """Strictly allowlisted visible evidence — never contains private labels or future data."""

    id: str = Field(default_factory=lambda: new_id("snp"))
    schema_version: int = SCHEMA_VERSION
    episode_id: str
    domain: str
    t_start: float
    t_end: float
    sample_rate_hz: float
    channels: list[ChannelSample]
    visible_evidence_hash: str = ""
    created_at: str = Field(default_factory=utc_now)

    def compute_hash(self) -> str:
        return stable_hash(
            {
                "domain": self.domain,
                "t_start": self.t_start,
                "t_end": self.t_end,
                "sample_rate_hz": self.sample_rate_hz,
                "channels": [c.model_dump() for c in self.channels],
            }
        )


class PrivateLabel(StrictModel):
    """Hidden ground truth reserved strictly for evaluation and post-hoc review."""

    id: str = Field(default_factory=lambda: new_id("lbl"))
    schema_version: int = SCHEMA_VERSION
    episode_id: str
    outcome: str
    observable_state: str
    evaluator_version: str = "1.0"
    eligible_for_eval: bool = True
    uncertainty_reason: str | None = None
    created_at: str = Field(default_factory=utc_now)


class Episode(StrictModel):
    id: str = Field(default_factory=lambda: new_id("ep"))
    schema_version: int = SCHEMA_VERSION
    domain: str
    source_kind: Literal["synthetic", "recorded", "fixture"]
    group_id: str
    split: Literal["train", "validation", "test", "demo"] = "train"
    scenario_config_hash: str
    generator_version: str
    seed: int
    data_hash: str
    created_at: str = Field(default_factory=utc_now)


class EvidenceCitation(StrictModel):
    channel: str
    value: str
    unit: str
    time_range: str


class DiagnosisOutput(StrictModel):
    observable_condition: str
    supporting_measurements: list[EvidenceCitation] = Field(default_factory=list)
    possible_causes: list[str] = Field(default_factory=list)
    uncertainty: str
    suggested_inspection: str


class ResponseRecord(StrictModel):
    id: str = Field(default_factory=lambda: new_id("rsp"))
    schema_version: int = SCHEMA_VERSION
    snapshot_id: str
    prompt_hash: str
    rendered_input: str
    model_id: str
    model_hash: str
    adapter_id: str | None = None
    adapter_hash: str | None = None
    decoding_settings: dict[str, Any]
    raw_output: str
    parsed_diagnosis: DiagnosisOutput | None = None
    evidence_citations: list[EvidenceCitation] = Field(default_factory=list)
    latency_ms: float
    input_tokens: int
    output_tokens: int
    created_at: str = Field(default_factory=utc_now)


FeedbackIntent = Literal[
    "question",
    "acknowledgement",
    "observation",
    "correction",
    "like",
    "dislike",
]
ReviewState = Literal["pending", "approved", "rejected", "abstained", "disputed"]


class FeedbackRecord(StrictModel):
    id: str = Field(default_factory=lambda: new_id("fb"))
    schema_version: int = SCHEMA_VERSION
    response_id: str
    raw_text: str
    vote: str | None = None
    pseudonymous_reviewer: str = "local-operator"
    reviewer_expertise: Literal["student", "operator", "mechanical_expert", "researcher"] = "operator"
    consent_scope: bool = False
    intent: FeedbackIntent
    origin: Literal["human", "rule", "simulated"] = "human"
    review_state: ReviewState = "pending"
    rationale: str = ""
    evidence_supported: bool | None = None
    created_at: str = Field(default_factory=utc_now)


class PreferencePair(StrictModel):
    id: str = Field(default_factory=lambda: new_id("pair"))
    schema_version: int = SCHEMA_VERSION
    prompt_hash: str
    rendered_prompt: str
    preferred_text: str
    rejected_text: str
    preferred_response_id: str | None = None
    rejected_response_id: str | None = None
    feedback_ids: list[str]
    origin: Literal["human", "rule", "simulated"] = "human"
    group_id: str
    split: Literal["train", "validation", "test", "demo"] = "train"
    eligible: bool = False
    reviewer: str = "local-operator"
    content_hash: str = ""
    created_at: str = Field(default_factory=utc_now)


class DatasetFreeze(StrictModel):
    id: str = Field(default_factory=lambda: new_id("dsv"))
    schema_version: int = SCHEMA_VERSION
    name: str
    pair_ids: list[str]
    split_manifest: dict[str, int]
    preprocessing_version: str = "1.0"
    digest: str
    frozen_at: str = Field(default_factory=utc_now)


JobStatus = Literal["queued", "running", "cancelling", "completed", "failed", "interrupted", "cancelled"]


class JobRecord(StrictModel):
    id: str = Field(default_factory=lambda: new_id("job"))
    schema_version: int = SCHEMA_VERSION
    method: Literal["sft", "dpo", "reinforce", "evaluate", "legacy_a2", "legacy_a3"]
    base_hash: str
    parent_hash: str | None = None
    dataset_version: str | None = None
    config: dict[str, Any]
    code_revision: str = "working-tree"
    progress: float = 0.0
    status: JobStatus = "queued"
    heartbeat_at: str = Field(default_factory=utc_now)
    pid: int | None = None
    artifact_path: str | None = None
    error: str | None = None
    created_at: str = Field(default_factory=utc_now)


class RolloutRecord(StrictModel):
    id: str = Field(default_factory=lambda: new_id("rol"))
    schema_version: int = SCHEMA_VERSION
    policy_version: str
    prompt_id: str
    output_token_ids: list[int]
    sampling_settings: dict[str, Any]
    reward_source: str
    reward: float
    advantage: float
    update_id: str
    created_at: str = Field(default_factory=utc_now)


class ActivationRecord(StrictModel):
    id: str = Field(default_factory=lambda: new_id("act"))
    schema_version: int = SCHEMA_VERSION
    prior_version: str | None
    candidate_version: str
    validation_report: dict[str, Any]
    actor: str
    reason: str
    rollback_target: str | None
    timestamp: str = Field(default_factory=utc_now)
