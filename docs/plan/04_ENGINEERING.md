# Implementation guide

## Workspace and ownership

Create P:\Final Year Project\RLHF-SLM-Research as a sibling of the legacy project. Keep the original path, database, source, model and eight audit files intact. Never clear the parent directory. Build new code and a new SQLite database. Only track A reads verified historical inputs. A fresh Git repository lives in the new root only. Ignore .env, datasets with identities, databases, weights, archives, private logs, generated dependencies and checkpoints. Review staged files before a local commit. No remote push.

Proposed layout

| Path | Responsibility |
|---|---|
| src/core | Evidence, feedback, lineage, event contracts and domain interfaces |
| src/domains/cnc | Signals, feature extraction, replay, simulation and rubric |
| src/runtime | Local model loading, chat templates, GPU lease and adapter selection |
| src/learning | Pair export, SFT, DPO, direct RL and checkpoint verification |
| src/evaluation | Frozen tasks, blind comparisons, statistics and reports |
| src/legacy | Read-only importers and isolated historical scorer |
| src/api and src/worker | FastAPI, SQLite migrations, job queue and progress events |
| web | React, TypeScript, Vite, local Three.js assets and charts |
| configs, tests, docs, research | Versioned parameters, checks, decisions and data cards |
| local, runs | Ignored inputs, DB, outputs and private manifests |

### Local setup

Audit the existing interpreter without installing into it. Check whether editable package paths point at the old source. Create an isolated environment in the new root using compatible pinned versions after confirming disk space. Use the existing local model via a configured absolute path. No duplicate weight downloads. Record Python executable, pip check, torch CUDA build, driver, bitsandbytes NF4 load, actual adapter target modules and peak memory. Run a short generation and one tiny adapter update on a clearly labelled fixture before long jobs. Report a failed probe as a failure. Python 3.14 compatibility and local package wheels must be checked on this machine.

Use native PowerShell 5.1, full command names and quoted paths. Use npm.cmd if npm.ps1 is blocked. No system execution-policy changes. Docker, WSL and Ollama are optional. Avoid simultaneous model loading in Ollama and Transformers. Never close a user's processes automatically. Use local assets, locked dependency files, a localhost-only server, Transformers local_files_only and HF_HUB_OFFLINE=1. Disable external telemetry, tracking services and CDN assets. Prepare dependencies and permitted datasets before an offline test.

### Contracts

Use typed schemas and immutable IDs. Every persisted record includes UTC timestamp and schema version.

| Record | Mandatory fields beyond ID |
|---|---|
| Episode | source kind, group, split, scenario config hash, generator version, seed, data hash |
| Snapshot | episode ID, start/end, units, sample rate, missingness, features, visible evidence hash |
| Private label | episode ID, outcome, evaluator version, eligibility, uncertainty reason |
| Response | snapshot ID, prompt hash, rendered input, model and adapter hashes, decoding settings, raw output, parsed diagnosis, evidence citations, timings |
| Feedback | response ID, raw text or vote, pseudonymous reviewer, consent scope, intent, origin, review state and rationale |
| Pair | prompt hash, preferred and rejected response IDs, feedback IDs, origin, group, eligibility and reviewer |
| Dataset | sorted IDs, split manifest, preprocessing version, digest and freeze time |
| Job | method, base/parent hashes, dataset version, config, code revision, progress, status, heartbeat, artifacts and errors |
| Rollout | policy version, prompt ID, output token IDs, sampling settings, reward source, advantage and update ID |
| Evaluation | run ID, dataset and scorer hashes, per-case output IDs, outcomes, timings, metrics and exclusions |
| Activation | prior version, candidate, validation report, actor, reason, timestamp and rollback target |

An episode source object may contain hidden labels. Construct model inputs by allowlisting fields from Snapshot. Never serialize the original object into a prompt. Enforce train eligibility in the backend and export path. Reject unknown fields for writes. Use foreign keys, migrations, transactions and idempotency keys. Keep approved rows immutable by appending superseding decisions.

### API contract

| Method and route | Behaviour |
|---|---|
| GET /api/health | Local mode, model state, DB readiness, GPU lease and last error |
| POST /api/episodes | Create a replay or seeded simulation and return run ID |
| POST /api/episodes/{id}/events | Pause, resume or inject a simulated event |
| GET /api/stream | Server-sent telemetry and job events with resumable IDs |
| POST /api/diagnoses | Enqueue from an immutable snapshot, return 202 and job ID |
| POST /api/feedback | Persist an interaction once and return intent and review state |
| POST /api/reviews | Record human decision, rationale and evidence links |
| POST /api/datasets/freeze | Validate provenance and disjoint groups before generating a digest |
| POST /api/jobs | Queue a bounded training or evaluation job with method and dataset IDs |
| GET /api/jobs/{id} | Stage, counts, memory, artifact paths and failure reason |
| POST /api/jobs/{id}/cancel | Request safe cancellation at a checkpoint boundary |
| GET /api/evaluations/{id} | Per-case matched results and aggregate report |
| POST /api/models/{id}/activate | Require passed validation, explicit operator action and a working fallback |
| POST /api/models/rollback | Restore and smoke-test the previous verified version |

Return 422 for invalid records, 409 for duplicate conflicting actions or illegal state transitions and 503 for unavailable runtime. Never silently substitute canned output. Serve the built web client on the same origin. Keep privileged evaluation data out of operator endpoints.

### Job control and failure recovery

One GPU worker holds an exclusive lease. Simulator and API continue on CPU. Queue new diagnoses while training and show that state. Snapshot the current model ID on request. Use bounded queues and discard obsolete automatic requests with explicit event logs. Never run competing GPU workers after hot reload.

Persist queued, running, cancelling, completed, failed and interrupted states. On restart reconcile heartbeat and process identity. Resume only a compatible checkpoint with optimizer, RNG and loader state. Otherwise create a linked new attempt. For an out-of-memory error, record available resources, release the worker, retry once with a documented smaller intact input or configuration and assign a new attempt ID. A changed configuration is a different experiment.

Save adapters in temporary version directories, checksum, validate reload, then atomically publish. Keep the previous active version until the replacement passes the load probe. Reject activation for a wrong base hash, missing configuration, leakage, failed guard tests, invalid outputs or an unreviewed decision. A demotion must not erase results.

### Build commands to implement

Expose these commands in the new project through a real CLI. They are requested interfaces, not existing commands. Document exact PowerShell instructions after testing them.

- doctor, inventory-legacy, rescore-legacy, evaluate-legacy, retrain-legacy
- prepare-data, validate-splits, simulate, baseline, serve
- export-preferences, train, evaluate, compare, activate, rollback
- offline-check, export-evidence, status

Use a config path, run ID and track wherever relevant. A dry run must display resource estimates, selected groups and output paths. Generate a keyed run directory with config, environment, manifest, metrics, predictions, errors, logs and checksums. Never store access tokens in a manifest.
