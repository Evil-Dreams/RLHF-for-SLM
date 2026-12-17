# EXPERIMENT_LOG

| Run ID | Track | Method | Dataset / Source | Status | Summary |
| --- | --- | --- | --- | --- | --- |
| `track_a_a0_a1` | `historical` | Re-score (`A1`) | Legacy `dsv_d9cd2ab` + `raw_generations.jsonl` | Completed | `29/32` base, `28/32` adapted; epoch `8.59` vs `5.11` documented |
| `gpu_probe_20261217_inf` | `fixture` | 4-bit NF4 inference | CNC sim seed 42 | Completed | Load `14.33 s`, peak `2242.65 MB` VRAM, `6.02 s` / 96 tok |
| `gpu_probe_20261217_dpo` | `fixture` | DPO QLoRA (2-step) | Segregated 2-pair fixture | Completed | Peak `3363.2 MB` VRAM, `3.98 s`, `loss=0.7225`, cold reload OK |
| `track_b_human_pilot` | `human-feedback` | DPO vs REINFORCE | Pending human judgments | Pending | UI, evidence gate, and `ANNOTATION_GUIDE.md` ready |
