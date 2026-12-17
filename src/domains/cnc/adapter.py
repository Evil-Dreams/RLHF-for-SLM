"""CNC domain adapter implementing DomainAdapter without leaking private labels."""

from __future__ import annotations

import re
from typing import Any

from ...core.schemas import DiagnosisOutput, Episode, PrivateLabel, Snapshot
from .simulator import simulate_cnc_episode


class CNCDomainAdapter:
    domain_name = "cnc"

    def generate_episode(self, seed: int, scenario_config: dict[str, Any]) -> tuple[Episode, list[Snapshot], PrivateLabel]:
        ep, snaps, lbl, _ = simulate_cnc_episode(
            seed=seed,
            scenario_class=scenario_config.get("scenario_class", "stable"),
            split=scenario_config.get("split", "train"),
            family=scenario_config.get("family", "family_a"),
            hidden_label_override=scenario_config.get("hidden_label_override"),
        )
        return ep, snaps, lbl

    def render_prompt(self, snapshot: Snapshot, question: str | None = None) -> str:
        """Render prompt from strictly allowlisted Snapshot fields only (P03)."""
        lines = [
            f"Simulated CNC Milling Window [{snapshot.t_start:.1f}s - {snapshot.t_end:.1f}s] (sample_rate={snapshot.sample_rate_hz} Hz):",
        ]
        for ch in snapshot.channels:
            if ch.missing_fraction >= 1.0 or ch.mean is None:
                lines.append(f"- {ch.channel}: MISSING (missing_fraction={ch.missing_fraction:.2f}, unit={ch.unit})")
            else:
                lines.append(
                    f"- {ch.channel}: mean={ch.mean} {ch.unit}, peak={ch.peak} {ch.unit}, slope={ch.slope}, missing_fraction={ch.missing_fraction:.2f}"
                )
        lines.append("")
        if question:
            lines.append(f"Operator Question: {question}")
        else:
            lines.append(
                "Task: Summarize the observable condition citing channel names, values, units, and time range. "
                "State uncertainty explicitly if evidence is missing or ambiguous, and suggest a safe inspection."
            )
        return "\n".join(lines)

    def validate_claim_against_snapshot(self, claim_text: str, snapshot: Snapshot) -> dict[str, Any]:
        """Flag unsupported or contradictory operator claims against visible snapshot telemetry."""
        lower = claim_text.lower()
        ch_map = {c.channel: c for c in snapshot.channels}
        issues: list[str] = []

        # Check if operator claims bearing defect without sustained vibration or with missing channels
        if "bearing" in lower:
            vib = ch_map.get("vibration_rms")
            if vib and vib.peak is not None and vib.peak < 2.2:
                issues.append(
                    f"Claim mentions bearing defect, but vibration_rms peak is only {vib.peak} mm/s (within normal range)."
                )
            elif vib and vib.peak is not None and vib.slope is not None and abs(vib.slope) < 0.02:
                issues.append(
                    "Vibration is transient/flat; available measurements cannot confirm a bearing defect."
                )

        # Check if operator claims overheating when spindle_temp is nominal or missing
        if any(w in lower for w in ("overheat", "thermal runaway", "high temp")):
            temp = ch_map.get("spindle_temp")
            if temp and temp.mean is None:
                issues.append("spindle_temp is MISSING in this window; thermal claim is unsupported.")
            elif temp and temp.peak is not None and temp.peak < 50.0:
                issues.append(f"spindle_temp peak is {temp.peak} C, contradicting an overheating claim.")

        # Check any explicit numeric temperature claims (e.g. '85 C')
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*°?c\b", lower):
            claimed_c = float(m.group(1))
            temp = ch_map.get("spindle_temp")
            if temp and temp.peak is not None and abs(claimed_c - temp.peak) > 15.0 and abs(claimed_c - (temp.mean or 0.0)) > 15.0:
                issues.append(f"Claimed temperature {claimed_c} C does not match observed spindle_temp (mean={temp.mean}, peak={temp.peak} C).")

        return {
            "evidence_supported": len(issues) == 0,
            "issues": issues,
        }

    def score_diagnosis(self, diagnosis: DiagnosisOutput | None, raw_text: str, label: PrivateLabel) -> dict[str, Any]:
        """Score observable-state classification, citation presence, and abstention."""
        lower = raw_text.lower()
        target = label.observable_state

        predicted = "unknown"
        if any(w in lower for w in ("insufficient", "uncertain", "ambiguous", "transient", "cannot confirm", "inconclusive")):
            predicted = "ambiguous_transient_insufficient_evidence"
        elif any(w in lower for w in ("missing", "dropout", "unavailable", "sensor loss")):
            predicted = "sensor_dropout_missing_channels"
        elif any(w in lower for w in ("oscillat", "vibration", "imbalance")):
            predicted = "sustained_oscillatory_vibration"
        elif any(w in lower for w in ("progressive", "load", "thermal rise", "increasing")):
            predicted = "progressive_load_and_thermal_rise"
        elif any(w in lower for w in ("nominal", "normal", "stable", "no anomaly")):
            predicted = "nominal_operation"

        has_unit = bool(re.search(r"\d+\.?\d*\s*(°?c|mm/s|%|l/min)", lower))
        return {
            "target_state": target,
            "predicted_state": predicted,
            "correct": predicted == target,
            "has_numeric_citation": has_unit,
            "abstained": predicted == "ambiguous_transient_insufficient_evidence",
        }
