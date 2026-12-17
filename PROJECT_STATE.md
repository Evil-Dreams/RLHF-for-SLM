# PROJECT_STATE

**Last Updated:** 2026-12-17T21:55:00+05:30
**Current Milestone:** M1–M4 + M6/M8 Core Engineering Complete; Track B Human Study Ready (Pending Human Judgments)
**Project Root:** `P:\Final Year Project\RLHF for SLM`
**Legacy Root (Read-Only):** `P:\Final Year Project\Existing\RLHF for SLM`

---

## Environment & Hardware (Verified)
- **OS & Shell:** Windows 11 Home (10.0.26300, 64-bit), PowerShell 5.1
- **Hardware:** i7-13650HX (14C/20T), 15.71 GB RAM, RTX 3050 6GB Laptop GPU (Driver 610.88, CUDA UMD 13.3)
- **Python (`.venv`):** `3.12.10` (`torch 2.11.0+cu128`, `transformers 5.17.0`, `peft 0.20.0`, `trl 1.12.0`, `bitsandbytes 0.50.2`)
- **Local Base Model (Read-Only):** `P:\Final Year Project\Existing\RLHF for SLM\models\Phi-3-mini-4k-instruct`

## Startup Command & Port
```powershell
Set-Location "P:\Final Year Project\RLHF for SLM"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.\.venv\Scripts\python.exe -m src.cli serve --host 127.0.0.1 --port 8000
```

## Last Successful Checks
- `ruff check src tests scripts`: **All checks passed**
- `pytest -v`: **11 passed** (`tests/test_verification_matrix.py`, covering T01–T05, T07–T09, T11, pilot corpus, API & built UI)
- `web/` build (`tsc && vite build`): **Built** (`web/dist/index.html` + `assets/`)
- M1 `inventory-legacy`: **Integrity ok**, A0 audit + A1 re-score matching Paper Table III (`29/32` base, `28/32` adapted)
- GPU 4-bit Probe (`scripts/run_gpu_probes.py`): Base inference `2242.65 MB` VRAM / `6.02 s`; 2-step DPO QLoRA `3363.2 MB` VRAM / `3.98 s`; Cold reload `14.64 s` / `8.22 s`

## Blocked / Pending Stages
- **Track B Human Judgments (B3/B4/B5/B6):** Ready for human annotation via `http://127.0.0.1:8000/` and `research/ANNOTATION_GUIDE.md`. No synthetic labels substituted.
- **Track A A2/A3 Full 32-Case GPU Regeneration & 60-Step Retrain:** Infrastructure implemented (`src/learning/dpo.py`, `src/runtime/local_runtime.py`); not executed in full (~15–25 min GPU budget) during this build pass.
