# Master implementation prompt for Antigravity or VS Code

You are the implementation and research engineering agent for Vibishan Anandhan's final-year project, RLHF for Small Language Models. Read the planning pack beside this prompt, especially 01 through 06. This is authorization to implement and execute the local research project in a new sibling directory, including writing code, local tests, local Git history, project-scoped environment setup, bounded experiments and evidence generation. Start with actual work. Continue through every feasible stage. Do not return just another plan.

## 1. Work safely and preserve context

Use native Windows PowerShell. Legacy root is P:\Final Year Project\RLHF for SLM. New root is P:\Final Year Project\RLHF-SLM-Research. Locate the supplied planning pack by filename in the open workspace. Use the new root for all implementation. If it exists, inspect its state and resume without overwriting unrelated work. Read local AGENTS.md and legacy audit_2026_12 reports. The old Phase 0 hold applied to the audit. This prompt starts the clean build. Leave historical files, source, DB, model, papers and caches intact. No destructive resets, remote pushes, paid compute, cloud inference, system configuration changes or external uploads.

Copy this plan into docs/plan in the new root when needed. Initialize local Git there if absent and create appropriate ignores before staging. Keep participant data and heavy artifacts outside Git. Before coding create PROJECT_STATE.md, SESSION_LOG.md, DECISIONS.md, EXPERIMENT_LOG.md and RESUME_PROMPT.md from the handoff template. Update after every milestone and immediately before and after long commands. A future account or agent must be able to continue without prior chat. Commit tested logical units locally when Git identity is available. If unavailable keep a patch or record the diff and continue.

## 2. Establish what is real

Verify paths, free RAM, GPU use, disk, interpreter and package compatibility. The prior audit found i7-13650HX, 16 GB RAM and RTX 3050 6 GB. The current GPU test established only a small PyTorch operation. Confirm real quantized inference and a tiny adapter update separately. Reuse existing local HF weights read-only. Prepare isolated project dependencies and local web assets, pin working versions and avoid downloading a second copy. Record source, license and required space before any new public data or model download. Respect network and license restrictions. Never use the Ollama service as evidence that a Transformers adapter trained.

## 3. Execute in order

M1. Implement the preservation manifest, SQLite snapshot, legacy scorer import and A0–A1 from 02. Preserve all discrepancies including counts, loader length, epoch arithmetic and actual adapter modules. If only summaries survive, mark raw reconstruction blocked. Use the historical numbers exclusively in labelled reference columns.

M2. Implement a typed local model runtime, diagnosis schema, exclusive GPU worker, local checks and a minimal CLI. Run A2 and A3 with isolated outputs when the necessary artifacts exist. Compare all available paper metrics. Never tune to match the submitted numbers. Missing A inputs do not block B.

M3. Implement the data pipeline in 03. Acquire NASA Milling Wear if accessible and permitted. Inspect schema and actual labels before modeling. Build grouped splits, provenance checks, EDA, baseline and a synthetic simulator with a separate evaluator. If real data is unavailable, continue a clearly labelled simulation pilot. Keep bearing classification separate. Exclude answer keys and future observations. Create CLI replay and demonstrate fixed-seed repeatability.

M4. Build the smallest end-to-end working operator experience using 04 and 05. Connect real telemetry, trigger, inference, citations, intent handling, review and persistence. Build a lean three-axis view with synchronized plots. Do not spend the iteration budget on ornamental graphics. Run unit and integration tests first, then inspect browser states and both desktop sizes. Include a CPU-friendly fallback.

M5. Freeze the B study protocol, reviewed labels, group IDs and scoring rules before tuning. Build the base and context-only evaluation first. Benchmark Phi-3 and the smaller Qwen candidate when feasible. Record selection rationale on development data. Implement blind A/B capture and a review queue. Produce a usable local annotation task with exact launch instructions, number of judgments pending, reviewer guide and import validation. Do not impersonate participants or count synthetic labels as human.

M6. Build SFT, DPO and direct human-reward REINFORCE with a leave-one-out baseline as specified in 03. Use explicit config and real trainable adapters. Verify each method on clearly segregated tiny fixtures, including a sign test for rewards and frozen base checks. Run genuine human experiments only as eligible records arrive. Never replace a failed RL run with DPO under the same label. Do not train repeatedly on the same correction to manufacture an effect.

M7. Implement B3–B6, paired analysis, failure inspection, promotion and rollback. Report shortfalls and inconclusive findings. Do not use the final test set for tuning. Complete independent engineering and dry-run analysis on test fixtures while awaiting human data. Keep fixtures out of final results.

M8. Complete all 06 checks, offline packaging, local-only mode, run comparison charts, redacted evidence export and six-minute demonstration. Test in a disconnected session when the user has disabled networking. Do not disable their network yourself. An offline flag alone is partial evidence. Preserve the newest reproducible state and give exact commands for starting, stopping, resuming and demonstrating.

## 4. Operational discipline

Before each GPU job record available memory, command, model version, dataset hash, run folder, status, expected budget and resume strategy. Run one GPU job at a time. Prefer small real probes before full jobs. Write logs and progress to disk and reconcile active jobs after restart. Stop a failing configuration on nonfinite loss, corrupt data or resource exhaustion. Record any changed configuration under a fresh run ID. Never terminate unrelated processes.

If a stage requires human input or unavailable hardware, save the precise blocker, continue all other independent tasks and provide the smallest concrete action needed. For real rankings give the local page and examples ready to review. For missing historical material list exact filenames and affected claims. If execution time runs low, checkpoint before losing context.

## 5. Completion report

Deliver a working local repository, tested commands, implementation status by P01–P14, run inventory, reproduced versus reported comparison, new experiments with denominators and provenance, failed trials, measured resources, offline verification status, screenshots, research report and demonstration script. Distinguish implemented, tested on fixtures, run on real data, run with real humans and independently reproduced. Never mark pending research complete. The submitted paper remains unchanged.

Begin M1 immediately after reading the pack.
