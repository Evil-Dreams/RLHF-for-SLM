"""Domain-neutral interfaces so core/learning/evaluation never import CNC-specific code."""

from __future__ import annotations

from typing import Any, Protocol

from .schemas import DiagnosisOutput, Episode, PrivateLabel, Snapshot


class DomainAdapter(Protocol):
    """Protocol implemented by any domain (e.g. CNC milling or a toy fixture domain)."""

    domain_name: str

    def generate_episode(self, seed: int, scenario_config: dict[str, Any]) -> tuple[Episode, list[Snapshot], PrivateLabel]:
        ...

    def render_prompt(self, snapshot: Snapshot, question: str | None = None) -> str:
        ...

    def validate_claim_against_snapshot(self, claim_text: str, snapshot: Snapshot) -> dict[str, Any]:
        """Check whether numeric/channel claims are supported by visible snapshot evidence."""
        ...

    def score_diagnosis(self, diagnosis: DiagnosisOutput | None, raw_text: str, label: PrivateLabel) -> dict[str, Any]:
        ...
