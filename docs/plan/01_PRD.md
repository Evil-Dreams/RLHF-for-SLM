# RLHF for Small Language Models
## Product requirements and research scope

**Revision 1.0 · 17 December 2026 · Vibishan Anandhan and project team**  
Status — proposed implementation. No new measurements are claimed in this document.

### What the demonstration must answer

When an operator challenges a diagnosis, can a small model reconsider the evidence now, learn from a verified correction later, and make fewer mistakes on a different machine run? How much time, memory and operator effort does that cost?

The deliverable is a reusable local learning framework. The first application is a simulated milling workstation. The central research risk is that a model can learn to write more polished explanations while getting fewer diagnoses right. Show accuracy and presentation separately throughout.

### Two independent deliverables

| Track | Demonstration | Success condition |
|---|---|---|
| A · ICAAIC-134 | Reconstruct the reported Phi-3 experiment, replay archived outputs, then attempt fresh evaluation and retraining | Each reported value is linked to a source, a fresh measurement, a discrepancy or a documented evidence gap |
| B · New work | Collect real preferences, test evidence review, train small adapters and evaluate repeated updates | A reproducible comparison reports positive, negative or inconclusive outcomes and costs, including a reward-driven RL attempt |

A smaller model, new simulator, new dataset or new scoring rubric changes the experiment. Keep those changes in B. A historical checkpoint evaluation and a full retraining run must have separate run IDs. A failed reproduction is a finding.

### Users and boundaries

- **Operator** observes a simulated run, asks for an explanation, corrects it or supplies an observation. The application provides diagnostic support only. It has no machine control connection.
- **Reviewer** checks evidence and feedback origin, resolves disputed records and can abstain. Display the reviewer's actual expertise category.
- **Researcher** freezes datasets, launches jobs, compares matched cases and promotes or rejects a candidate.
- **Examiner** opens a read-only evidence view and follows a result back to its input, model, output, scoring rule and run log.

Start with local single-user operation and explicit role selection. A role selector does not authenticate a person. Keep participant identities outside the working dataset. Require recorded consent for research use.

### Requirements and acceptance

| ID | Required behaviour | Observable acceptance test |
|---|---|---|
| P01 | Restore a session from disk | A new process opens the same run ID and displays its last completed stage without replaying a job |
| P02 | Reproduce a scenario | Same configuration, generator version and seed yield identical telemetry and event hashes |
| P03 | Keep labels private | Changing hidden labels alone leaves the model request byte-identical |
| P04 | Explain evidence locally | A request produces a traceable response with cited channels, values, units and time range, or a visible error |
| P05 | Handle ambiguity | Incomplete or conflicting evidence allows an explicit uncertain answer and a request for missing information |
| P06 | Capture feedback accurately | A correction points to the exact response, context and model version. A like, dislike or acknowledgement alone creates no preference pair |
| P07 | Protect training data | Unsupported assertions wait for review. Rejected, disputed, unconsented and test records never enter the training export |
| P08 | Show persistent learning | Save and reload a candidate in a fresh process. Verify changed trainable tensors and compare unseen cases with empty conversation history |
| P09 | Support actual RL | A distinct run records sampled policy outputs, human-derived rewards, advantages, update diagnostics and policy changes. Where infeasible, display the blocker |
| P10 | Compare fairly | Base and candidates share the evaluation manifest, prompts and decoding configuration. Missing predictions remain visible |
| P11 | Preserve a known working version | An activation requires an explicit researcher action after checks. Rollback restores the previous adapter hash and reproduces a fixed probe within recorded tolerance |
| P12 | Work offline | With networking disabled after preparation, start, replay, generate, record feedback, train a small local job, evaluate and reload without remote calls |
| P13 | Support portable domains | A second tiny fixture domain exercises feedback, training export and scoring without CNC imports in core |
| P14 | Show actual runtime state | Unloaded, queued, training, failed, cancelled and active states are driven by backend events. A disconnected UI never shows fabricated progress |

### First operator journey

Select a recorded milling run. Replay a stable interval, then a changing interval. A detector identifies a measurable deviation and queues one explanation for the event. An operator suggests a bearing defect. The assistant should examine the evidence and say when the available measurements cannot identify a bearing defect. Capture this as a proposed correction. An independent reviewer checks the record and can withhold it. Then replay an approved example, follow its dataset membership and inspect a subsequent training run. Close the conversation, reload the adapter and compare a different eligible case.

A successful demonstration may end with a rejected adapter. An unchanged or worse result teaches the panel what the experiment found.

### Scope and constraints

Use native Windows and a single RTX 3050 laptop GPU first. The audit reported 6 GB VRAM, 15.71 GB system RAM, 4.74 GB available at audit time and 34.58 GB free on P. Recheck at launch. These are observations from a previous session. Treat operating memory and current free space as variables.

Include a three-axis visual simulator, an optional recorded-data replay mode, local language inference, blinded preference collection, score inspection, local training and a read-only evidence export. Defer voice, cloud APIs, remote deployment, user management, a full CAD system and physical actuation. A laptop demonstration establishes laptop feasibility. A separate physical edge run is required for stronger claims.

### Delivery sequence

1. Preserve prior evidence and implement an independent reproduction runner.
2. Build replay, data checks, grouped splits and a locked baseline before any new tuning.
3. Deliver the minimal operator screen and genuine annotation workflow.
4. Train and validate comparison methods. Test explicit reinforcement learning within measured resources.
5. Finalize UI, offline operation, evidence export and panel rehearsal.

Proceed through independent work if one track is blocked. Use the verification matrix in 06 before presenting results.
