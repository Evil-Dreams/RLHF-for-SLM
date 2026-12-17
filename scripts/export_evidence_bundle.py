"""M8: Export offline-readable research evidence bundle and run register."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    probe_path = root / "runs" / "gpu_probe_20261217" / "probe_summary.json"
    probe = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.is_file() else {}

    reg_path = root / "research" / "registers" / "run_register.csv"
    rows = [
        ["track_a_a0_a1", "A", "historical_recomputation", "legacy_snapshot_dsv_d9cd2ab", "completed", "29/32 base, 28/32 adapted; epoch 8.59 vs 5.11 documented"],
        ["gpu_probe_20261217_inf", "B_fixture", "4bit_nf4_inference", "cnc_sim_seed_42", "completed", f"load={probe.get('inference_probe', {}).get('load', {}).get('load_seconds')}s, peak={probe.get('inference_probe', {}).get('load', {}).get('peak_gpu_allocated_mb')}MB"],
        ["gpu_probe_20261217_dpo", "B_fixture", "dpo_qlora_2step", "segregated_2pair_fixture", "completed", f"peak={probe.get('dpo_fixture_probe', {}).get('peak_gpu_allocated_mb')}MB, loss={probe.get('dpo_fixture_probe', {}).get('metrics', {}).get('train_loss')}"],
        ["track_b_human_pilot", "B", "dpo_vs_reinforce", "pending_human_judgments", "blocked_awaiting_human_data", "Annotation guide and UI ready; no synthetic labels substituted"],
    ]
    with reg_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "track", "method", "dataset_source", "status", "summary"])
        w.writerows(rows)

    bundle = [
        "# Research Evidence Bundle (Offline-Readable)",
        "",
        "## 1. Track A — Historical ICAAIC-134 Preservation & A0–A1",
        "- See [track_a_a0_a1_report.md](track_a_a0_a1_report.md) and [reproduction.csv](registers/reproduction.csv).",
        "- A1 re-score of archived `raw_generations.jsonl` exactly matches Paper Table III (29/32 base vs 28/32 adapted).",
        "- A2 (fresh 32-case regeneration) and A3 (fresh 60-step retrain) remain ready to run via `src/learning/dpo.py`.",
        "",
        "## 2. Track B — Hardware & Method Verification",
        f"- **4-bit Inference Probe:** Load `{probe.get('inference_probe', {}).get('load', {}).get('load_seconds')} s`, Peak VRAM `{probe.get('inference_probe', {}).get('load', {}).get('peak_gpu_allocated_mb')} MB`, Latency `{probe.get('inference_probe', {}).get('latency_ms')} ms` (96 tokens).",
        f"- **2-Step DPO Fixture Probe:** Peak VRAM `{probe.get('dpo_fixture_probe', {}).get('peak_gpu_allocated_mb')} MB`, Train Loss `{probe.get('dpo_fixture_probe', {}).get('metrics', {}).get('train_loss')}`, Adapter Hash `{probe.get('dpo_fixture_probe', {}).get('adapter_hash')}`.",
        f"- **Cold Reload Probe:** Load `{probe.get('cold_reload_probe', {}).get('load', {}).get('load_seconds')} s`, Latency `{probe.get('cold_reload_probe', {}).get('latency_ms')} ms`.",
        "- **REINFORCE Leave-One-Out (B5):** Verified via unit tests (`test_t07_p09_reinforce_sign_masking_and_stale_rejection`) for gradient sign reversal, completion-only prompt masking, and stale rollout rejection.",
        "",
        "## 3. Pending Human-Feedback Studies (Track B)",
        "- Genuine human judgments (B0–B6) are **pending human annotation** via [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md).",
        "- No synthetic or rule-derived pairs are labelled as human.",
    ]
    (root / "research" / "EVIDENCE_BUNDLE.md").write_text("\n".join(bundle) + "\n", encoding="utf-8")
    print("Evidence bundle exported.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
