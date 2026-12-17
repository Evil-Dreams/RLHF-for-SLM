# Research Evidence Bundle (Offline-Readable)

## 1. Track A — Historical ICAAIC-134 Preservation & A0–A1
- See [track_a_a0_a1_report.md](track_a_a0_a1_report.md) and [reproduction.csv](registers/reproduction.csv).
- A1 re-score of archived `raw_generations.jsonl` exactly matches Paper Table III (29/32 base vs 28/32 adapted).
- A2 (fresh 32-case regeneration) and A3 (fresh 60-step retrain) remain ready to run via `src/learning/dpo.py`.

## 2. Track B — Hardware & Method Verification
- **4-bit Inference Probe:** Load `14.327 s`, Peak VRAM `2242.65 MB`, Latency `6021.93 ms` (96 tokens).
- **2-Step DPO Fixture Probe:** Peak VRAM `3363.2 MB`, Train Loss `0.7225495874881744`, Adapter Hash `1de2966726fb5b81dec6321e9a502825e583238fd00f1c4050cb080ad1190d14`.
- **Cold Reload Probe:** Load `14.641 s`, Latency `8218.8 ms`.
- **REINFORCE Leave-One-Out (B5):** Verified via unit tests (`test_t07_p09_reinforce_sign_masking_and_stale_rejection`) for gradient sign reversal, completion-only prompt masking, and stale rollout rejection.

## 3. Pending Human-Feedback Studies (Track B)
- Genuine human judgments (B0–B6) are **pending human annotation** via [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md).
- No synthetic or rule-derived pairs are labelled as human.
