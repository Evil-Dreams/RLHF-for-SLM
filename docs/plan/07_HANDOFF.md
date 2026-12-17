# Persistent handoff template

## PROJECT_STATE.md

Current milestone and last verified change • project and legacy paths • interpreter and shell • hardware at last probe • current code revision • active model and adapter hashes • dataset and split versions • port and startup command • last successful check • blocked stages and precise evidence needed • outstanding tests • next executable action.

## SESSION_LOG.md

Append one entry per meaningful task. Record date and time with timezone, working directory, exact command, code revision, changed files, result, exit code, run ID and log path. Exclude secrets. Before long jobs include PID, job state, output path and restart strategy. Afterward reconcile actual status.

## DECISIONS.md

Record question, options, evidence used, decision, scope, consequences and what would change the decision. Label proposals separately from measured findings.

## EXPERIMENT_LOG.md

Link each run to the run register, frozen protocol, source revision, raw predictions, plots and failures. Distinguish historical, fixture, synthetic, recorded-data and genuine human-feedback outcomes.

## RESUME_PROMPT.md

Read PROJECT_STATE.md, the last entries of SESSION_LOG.md, DECISIONS.md, EXPERIMENT_LOG.md and docs/plan/MASTER_PROMPT.md. Inspect Git status, current processes and persisted job state. Verify outputs before trusting a completion entry. Resume the first incomplete authorized milestone. Keep the historical directory intact. Never duplicate a running training job or replace human labels with generated data. Update these records before finishing. Report measured results, blockers and the next exact command.
