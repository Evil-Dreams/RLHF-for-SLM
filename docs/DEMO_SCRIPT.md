# Six-Minute Panel Demonstration Script

## Startup (Offline Mode)
```powershell
Set-Location "P:\Final Year Project\RLHF for SLM"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.\.venv\Scripts\python.exe -m src.cli serve --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000/` at `1440x900` (or `1366x768`).

## Minute-by-Minute Walkthrough

| Time | Action in UI / Terminal | Key Point to Explain |
| --- | --- | --- |
| **0–1 min** | Show `research/track_a_a0_a1_report.md` and `research/registers/reproduction.csv`. | Track A preserved the legacy SQLite snapshot, reproduced A1 scores (29/32 base, 28/32 adapted), and documented the epoch (8.59 vs 5.11) and fused-layer discrepancies. |
| **1–2 min** | In **Simulation**, select `progressive_load` (seed `42`) and click **Start / Replay**. | Commanded X/Y/Z toolpath motion is decoupled from fault progression; missing data stays missing (`sensor_dropout`). |
| **2–3 min** | Submit a question (`Could it be the bearing?`) and an unsupported claim (`Severe bearing defect at 95 C`). | Intent classifier separates questions/acknowledgements from corrections; evidence validator flags unsupported claims before training. |
| **3–4 min** | Show `runs/gpu_probe_20261217/probe_summary.json` and the **Learning** tab. | Real 4-bit NF4 QLoRA updates run on the 6 GB RTX 3050; provenance distinguishes `human`, `rule`, and `simulated` sources. |
| **4–5 min** | Show cold-reload probe & `test_t07_p09_reinforce_sign_masking_and_stale_rejection`. | Contrast ephemeral in-context reconsideration (`B1`) with persistent LoRA weight updates (`B2`/`B4`/`B5`) verified in a fresh process. |
| **5–6 min** | Show `Experiments` tab, `paired_comparison_summary`, and `rlhf-slm rollback`. | Promotion is gated on validation; rollback restores the previous verified adapter hash. State clearly what remains pending human data. |
