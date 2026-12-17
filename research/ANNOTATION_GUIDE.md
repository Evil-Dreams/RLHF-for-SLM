# Track B Human Annotation & Review Guide

## Purpose
This guide defines the blinded human evaluation and evidence-review workflow for **Track B** (separate from Track A historical reproduction).

## Rules
1. **No Participant Impersonation:** Never generate or label synthetic/LLM judgments as human.
2. **Consent & Pseudonymization:** Record `pseudonymous_reviewer`, `reviewer_expertise` (`student`, `operator`, `mechanical_expert`, `researcher`), and `consent_scope` (`true`/`false`) before accepting any training-eligible feedback.
3. **Blinded A/B Comparison:**
   - Two anonymized answers (**A** and **B**) are shown in randomized, counterbalanced order for the same visible telemetry snapshot.
   - Allowed choices: `A`, `B`, `tie`, `both_wrong`, `uncertain`.
   - Record which facts in the visible snapshot justify the choice and whether either answer contains an unsupported causal claim.
4. **Evidence Screening (B4 vs B3):**
   - A correction is **approved** only if every numeric/channel claim is supported by the visible snapshot and avoids privileged future/hidden labels.
   - Unsupported assertions (e.g., claiming a bearing defect when `vibration_rms` is nominal or missing) must be marked `rejected` or `abstained`.

## Launch Instructions
1. Start the local server in offline mode:
   ```powershell
   $env:HF_HUB_OFFLINE="1"
   $env:TRANSFORMERS_OFFLINE="1"
   .\.venv\Scripts\python.exe -m src.cli serve --host 127.0.0.1 --port 8000
   ```
2. Open `http://127.0.0.1:8000/` in your browser.
3. Switch to the **Simulation** tab, generate an episode, click **Explain Evidence**, and submit corrections/questions under **Operator Feedback**.
4. Switch to the **Learning** tab to inspect the review queue and provenance.
5. Record completed judgments in `research/registers/feedback.csv`.
