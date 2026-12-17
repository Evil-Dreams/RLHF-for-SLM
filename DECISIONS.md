# DECISIONS

## D001 — Workspace & Path Override (2026-12-17)
- **Question:** Where do the legacy and new implementations live?
- **Decision:** Per user instruction, legacy read-only root is `P:\Final Year Project\Existing\RLHF for SLM`, and the new clean implementation root is `P:\Final Year Project\RLHF for SLM`.
- **Consequences:** All new code, `.venv`, `local/`, `runs/`, and Git history live in `P:\Final Year Project\RLHF for SLM`; `Existing\` is accessed strictly read-only.

## D002 — Python Environment & Weight Reuse (2026-12-17)
- **Question:** How to set up Python dependencies without duplicating 7.12 GB model weights?
- **Decision:** Create an isolated `.venv` in `P:\Final Year Project\RLHF for SLM\.venv` (using `uv` or `python -m venv`), and reference `P:\Final Year Project\Existing\RLHF for SLM\models\Phi-3-mini-4k-instruct` read-only via absolute path in configuration.
- **Consequences:** Saves >7 GB on `P:` while keeping dependencies completely isolated from `Existing\`.
