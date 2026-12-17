# Operator experience and demonstration

## Layout

Design around a 1440 × 900 laptop viewport and verify at 1366 × 768. Use a white background, charcoal text, cobalt #1747B7 actions, restrained grey dividers, and amber or red only for state changes. Show status with text as well as color. Use local fonts. Keep a slim top navigation with Simulation, Learning and Experiments. Avoid a permanent sidebar.

| Space | Content | Main action |
|---|---|---|
| Header | Local runtime, simulation or replay, active model and adapter | Inspect model version |
| Left 65% | Three-axis mill, axes, workpiece, spindle, cutting path, time cursor | Start, pause, replay |
| Below machine | Up to four live signals with units and gaps | Inspect a time window |
| Right 35% | Event-linked explanation, evidence, conversation and feedback | Ask or correct |
| Bottom strip | Time, active event, last sample, queued work | Jump to event |

At narrow widths stack the machine above the assistant, collapse charts into a drawer and keep the input reachable. Keyboard access, visible focus, reduced motion and non-color labels are required. On a weak GPU use a static orthographic view and live charts. No fake frame rate or artificial typing delays.

## What moves and why

The simulation clock drives both motion and measurements. Axis positions come from commanded X/Y/Z paths with configurable travel limits. Show spindle rotation and tool path independently of vibration. Do not exaggerate a displacement into an apparent machine failure. When recorded data lacks motion coordinates, label visual motion illustrative and keep timestamps aligned. Pause freezes time, telemetry and the selected evidence window. Replay restores the same seed and scenario.

A researcher drawer injects a simulated event and sets severity and timing. Hide the injection label from blinded reviewers and from the model. Do not display injected causes in the diagnostic panel. Ask the model for an observable condition, supporting measurements, possible causes, uncertainty and a suggested inspection. Treat it as advisory text.

## Interaction sequence

1. Start a normal replay. Show time, units and data source.
2. A sustained deviation creates an event marker. The assistant shows “Analyzing 12.0–14.0 s” using the actual window. Clicking an evidence citation highlights that interval.
3. If the operator writes “I will check”, acknowledge and record it without creating a preference pair. If the operator writes “Could it be the bearing?”, offer analysis as a question. If ambiguous, let the operator correct the intent.
4. An explicit correction opens a review card with original answer, proposed answer, matching evidence and unresolved factual claims. The immediate follow-up is labelled “Reconsidered in this chat”. Show the active version unchanged.
5. In Learning, show blinded A/B choices, ties, both wrong and uncertainty. Keep review queue, eligible count, exclusion reasons and frozen dataset hash accessible. Distinguish human, rule and simulated sources on provenance screens.
6. During training keep telemetry live. Display completed updates, actual memory, elapsed time and cancellation. Explain queued inference. A trained candidate remains inactive.
7. In Experiments, select two runs, inspect joined cases, denominators, quality changes, cost and errors. Show where one answer was right and the other wrong. Disable promotion until validation and reload checks pass. Keep rollback visible.

## Required states

Test missing model, no data, noisy signal, unavailable labels, unsupported correction, no human pairs, interruption, GPU out of memory, lost API connection, failed reload, rejected candidate and offline start. Show a specific recovery action. When running an archived demonstration, show “Recorded run” and its date throughout the screen.

## Panel rehearsal · six minutes

| Time | Show | Explain |
|---|---|---|
| 0–1 | Historical track A and the matched comparison | Which evidence exists and what you reproduced |
| 1–2 | Live simulation and synchronized plots | How a symptom differs from its cause |
| 2–3 | A question, a doubtful correction and an approved pair | Why acceptance depends on evidence |
| 3–4 | Actual training trace or clearly identified recorded job | What changed in the adapter and who supplied the signal |
| 4–5 | Cold restart and an unseen case | Difference between chat context and persistent parameters |
| 5–6 | Paired outcomes, resource chart and rollback | What improved, what regressed and what remains untested |

Use development or demo episodes for stage interaction. Never edit final test records during the demonstration. Show the same status even if a run had no benefit.
