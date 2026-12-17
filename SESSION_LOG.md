# SESSION_LOG

## 2026-12-17T21:42:00+05:30 — Workspace Initialization
- **Working Directory:** `P:\Final Year Project\RLHF for SLM`
- **Result:** Git initialized; `docs/plan/` and `research/registers/` populated; continuity files created.

## 2026-12-17T21:48:00+05:30 — Isolated Environment & M1–M4 Build
- **Command:** `uv venv --python 3.12 .venv` + `uv pip install -c constraints-cuda.txt --extra-index-url https://download.pytorch.org/whl/cu128 -e ".[dev]"`
- **Result:** 76 packages installed (`torch==2.11.0+cu128`, `transformers==5.17.0`, `peft==0.20.0`, `trl==1.12.0`, `bitsandbytes==0.50.2`).
- **M1 (`inventory-legacy`):** SQLite backup snapshot verified (`integrity_check: ok`), A0 discrepancies documented (epoch `8.5926` vs nominal `5.1064`, fused modules `qkv_proj`/`gate_up_proj`), A1 re-score matched Paper Table III (`29/32` base, `28/32` adapted).

## 2026-12-17T21:52:00+05:30 — Real GPU Probes & Verification Suite
- **Command:** `.\.venv\Scripts\python.exe scripts\run_gpu_probes.py` (offline `HF_HUB_OFFLINE=1`)
- **Result:** Exit code 0. 4-bit inference `2242.65 MB` VRAM (`6021.93 ms`), 2-step DPO QLoRA `3363.2 MB` VRAM (`3.98 s`, `loss=0.7225`), cold reload verified (`8218.8 ms`).
- **Command:** `.\.venv\Scripts\ruff.exe check src tests scripts` & `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** 0 lint errors, **11 passed** in `tests/test_verification_matrix.py`.
- **Command:** `npm.cmd run build` in `web/` -> `web/dist/` built in 696 ms.
