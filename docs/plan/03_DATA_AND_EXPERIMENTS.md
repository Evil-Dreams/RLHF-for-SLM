# B · Human feedback and adaptation protocol

## Freeze the scientific question

**Primary comparison.** Does reviewing human corrections against the available evidence improve diagnosis on unseen simulated cases relative to training on the same offered feedback with only basic quality checks? Compare two DPO adapters with the same base, update budget and prompt format. Report how many records review removed. A matched-count random subset control helps distinguish reviewing from simply using fewer examples.

**Secondary question.** Can direct reinforcement learning from fresh human rankings run on the same laptop and yield persistent changes at a measurable cost? Evaluate this separately from preference optimization. If participants or compute are insufficient, mark it exploratory or blocked.

Before training, timestamp the task, class definitions, exclusions, splits, metrics, training budget, evaluation seeds, endpoint, stopping rule and allowed comparisons. Preserve earlier versions. An improvement is never a completion requirement.

## Build three separate data sources

### 1. Recorded milling data

Start with [NASA Milling Wear](https://data.nasa.gov/dataset/milling-wear), provided by the UC Berkeley BEST Lab. Inspect usage conditions, source files, measurement units, wear labels VB, operating settings and independent tools or cases before using it. Report missing labels, invalid channels and sample counts by case. Keep raw data immutable and store download date, source URL, citation, filename, license status and SHA-256.

Use only features observable at inference. Recorded insert wear is an outcome. Exclude target wear, future samples, file names, sample order proxies, maintenance outcomes and labels from prompts. If no defensible wear categories exist, use a separate continuous wear benchmark with MAE in the documented unit. Never choose a wear threshold after looking at test performance. A secondary [CWRU bearing dataset](https://engineering.case.edu/bearingdatacenter/download-data-file) can provide a separate vibration task. It comes from a different rig. Never join its labels to milling records.

Produce a data card and plots for sample duration, coverage, missingness, wear trajectories, sensor ranges and variation by independent run. Verify time bases before frequency analysis. Compare a simple feature-based baseline with language-model outputs for the same task only when outcomes are comparable.

### 2. Controlled simulator

For a first pilot create 60 independent simulated episodes across stable operation, progressive load change, oscillatory deviation, sensor dropout and insufficient evidence. This is a proposed engineering fixture size. It does not establish statistical power. Vary speed, feed, onset, slope, noise and initial load independently of class where sensible. Reserve entire generator parameter families for transfer checks. If the injected cause cannot be distinguished from the signals, score symptom recognition or uncertainty instead of a hidden cause.

Define units, sampling rate and generator assumptions per channel. Keep drive trajectories separate from fault evolution. Generate high-rate vibration windows only if the sampling model supports them. Render downsampled summaries. Feature examples include window RMS, peak, slope, missing fraction, and a spectral peak only for adequately sampled, uniformly spaced signals. Missing data must stay missing. Fit normalization, event thresholds and reference ranges using training data only.

A detector may trigger analysis on a sustained deviation with cooldown. Log detector hits, misses, trigger lag and inference time separately. Test scheduled windows too, including normal intervals, to avoid scoring only cases the detector already selected.

### 3. Human judgments

Recruit willing participants through the project team. Follow institutional requirements for consent. Store pseudonymous reviewer IDs, experience category and permission for research use. Student raters can judge usefulness and clarity. Label mechanical claims as expert-verified only when a qualified reviewer checked them.

Show the same evidence and two anonymized answers in random order. Ask which is better supported, whether either contains an unsupported diagnosis, and what fact justifies the decision. Allow A, B, tie, both wrong and uncertain. Keep original choices and adjudication separately. Counterbalance side order. Use a second reviewer for a prespecified subset, initially 20%, and report agreement and disagreements. Avoid the same person training and judging the same case.

Start with a 10-case usability pilot. Aim for 100–200 genuine paired judgments if feasible, expanding the training pool with distinct episodes. Count repeated judgments separately from independent episodes. These are planning targets. Estimate necessary independent test groups from pilot discordance, a meaningful effect size and desired precision before a larger study. Underpowered runs remain descriptive pilots.

## Example of feedback handling

An operator writes “Check the bearing” after a vibration increase. Classify this as a request or hypothesis unless a specific correction is clear. If they report physical inspection, capture it as an external observation with its source. If neither the telemetry nor review supports a causal claim, abstain or ask a clarifying question. A validated correction must be a complete response suitable for the same original prompt. Exclude privileged future information from target responses. Store the original text and reviewed answer independently.

Use an explicit recorded decision for support, contradiction or uncertainty. Document the reviewer or evidence rule. A rule may flag implausible numbers. It cannot certify that the operator supplied a correct mechanical diagnosis. Never let the same hidden answer key construct the training target and judge the resulting model.

## Split and leakage controls

Group by physical tool, run or experiment before creating windows, prompts or alternative phrasings. In simulation group by underlying episode and shared trajectory family. Use a proposed 60/20/20 train/validation/test split where groups allow. Use grouped cross-validation for very small collections with nested selection if necessary. Never combine recordings and synthetic cases into one headline metric. Save a group manifest and content hashes. Test exact overlaps, near duplicates and shared templates. Never expose locked cases to the annotation queue, reward training, troubleshooting or checkpoint choice. Use a separate demonstration pool.

## Experiment grid

| Run | Training signal | Purpose |
|---|---|---|
| B0 | Frozen base, no conversation memory | Baseline |
| B1 | Correction included in current prompt, no update | Immediate context effect |
| B2 | SFT on approved preferred answers | Supervised baseline |
| B3 | DPO on eligible human contrasts before evidence screening | Offline research control |
| B4 | DPO on evidence-reviewed contrasts | Primary candidate |
| B5 | Fresh, blinded human ranking of current-policy samples with REINFORCE leave-one-out | Explicit RL feasibility |
| B6 | Repeat the strongest validation-selected method across three disjoint feedback batches | Retention and update cost |

Keep B3 isolated from deployment. Use a separate stress experiment with deliberately swapped preferences at proposed rates 0%, 10% and 20%, controlled by seed. Preserve originals and mark corruptions synthetic. Compare both pipelines on the same corruptions. Do not represent those swaps as actual operator mistakes.

Use Phi-3 for A. For B pilot the existing Phi-3 and, if resources permit, [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Compare on development cases with consistent evidence and output caps, each tokenizer's native chat template and no adapters. Select one model using memory fit, valid outputs and latency followed by accuracy on validation. Freeze that choice before final comparisons.

## Training and measurement

Use compact pilot settings as starting points only. Try NF4 with LoRA rank 8, alpha 16, dropout 0.05, one example per device, four accumulation steps and 512 total tokens if evidence and answers fit. Inspect truncation and preserve the complete response. Start SFT and DPO with a short 5-step test, learning rate 1e-5 and DPO beta 0.1. Use a validation-only budget of up to two epochs for the first B comparison. Record actual optimizer steps and examples consumed. For matched comparisons use identical update counts and disclose any resampling. Log precision, scheduler, gradient norms, trainable parameter count, reference-policy identity and optimizer. Check gradients, finite loss, adapter weight changes and reload.

**B5 uses direct human rewards.** For each training prompt sample two distinct answers from one frozen snapshot of the current policy. Store prompt tokens, completions, sampling probabilities and policy hash. Blind order and collect a real decision. Encode winner 1 and loser 0. With two samples the leave-one-out advantage is each reward minus the other reward. Ties have zero preference advantage. Skip ambiguous and both-wrong judgments for this pilot, report rates and never invent a winner. Pair-relative rewards make this a ranking-based REINFORCE experiment. Describe it precisely as a variant.

Use the same sampling distribution for scoring and policy updates. Begin with fresh on-policy batches, one update per batch, no stale rollouts, a small pilot learning rate of 1e-6, gradient clipping and a recorded drift check against the frozen reference. Compute completion-only log probabilities with padding and prompt masks. Minimize negative mean advantage-weighted summed log probability. A reference penalty, if used, must be separately specified and logged. Test sign and masking on a tiny fixture. Measure action probabilities before and after. Keep inference and reference passes sequential. If queue latency prevents fresh updates, freeze the policy while collecting the batch. If this fails on 6 GB, document measured limits and retry a smaller model or shorter intact examples. A separate learned reward model is an optional extension requiring enough independent labels and held-out reward evaluation.

For B6 retain each parent hash, record any replay buffer and compare held-out retention on a fixed development probe after each cycle. Keep a final untouched confirmation set. Test a cold restart with no retrieved answers, conversation history or prompt hints.

## Analysis plan

- Primary endpoint for B4 versus B3 is the paired change in correct observable-state classifications on independent simulated episodes. Pack a single prespecified query per episode for this endpoint. Score malformed responses as failures and report missing outputs. Analyze abstention separately on ambiguous cases.
- Report accuracy with counts, confusion matrix, macro F1, evidence citation errors, unsupported causal claims, completeness, abstention coverage and correctness among answered cases. For blinded evaluation show wins, losses, ties and both-wrong counts. State all denominators.
- For independent binary pairs report both discordant counts and the two-sided exact McNemar result. Estimate a 95% interval for the paired difference by resampling independent groups, preserving matched predictions. Report group count and wide intervals. Repeated seeds and windows are not independent new cases. Aggregate within groups first where appropriate.
- Run three training seeds when feasible. Report individual results plus spread. Use a fixed warm-up and synchronization, matched token caps and order counterbalancing for latency. Log median, p95, output tokens, tokens per second, wall time, allocated and reserved VRAM, system RAM, adapter size and human annotation minutes.
- Diagnose failure types using development data. Keep the final test locked until selections finish. Do not retune on a disappointing final result. New choices require a new evaluation version.

Publish the experiment manifest, split audit, raw predictions with redactions, paired table, accuracy-versus-cost plot, learning curves, retention curve and at least one failed case. No human win rate is defined without human votes.
