# A · Reproduce the submitted ICAAIC-134 experiment

## Source hierarchy

Use the submitted PDF “Final paper ICAAIC-134 (1).pdf” for claims. The supplied DOCX exposed IEEE template text during extraction, so verify what it renders before treating it as a manuscript. The final review slides, reviewer response and eight local audit reports provide context. Original code, immutable inputs, run manifests and raw outputs establish what ran. Record conflicts explicitly.

The submission correspondence documents receipt of email. It cannot substantiate any measurement. Keep personal mail, payment records and private certificates outside Git and demonstration bundles.

## Inventory before execution

Read the legacy root P:\Final Year Project\RLHF for SLM without changing its working files. Locate these items by content as well as path.

| Item | Expected evidence |
|---|---|
| var/slm_rlhf.db | 77 records, 75 rule-derived and two corrections, one approved and one pending |
| Frozen dataset dsv_d9cd2ab7eecf4ea1b2aef7838ac79fe1 | 76 pairs. Verify actual IDs, not counts alone |
| Training job job_c7cfc56e92224a2da11892fbdeff9f10 | Final 60-step run, adapter tensors, config, logs, training manifest |
| Candidate mdl_23c16cc4e08e4e0ca7c699c5396049fa | Verify join to job, adapter and generation records |
| research_results/rlhf_evaluation_final_20261015_043704 | Per-case predictions, summary, scoring logic and timing |
| benchmark_expanded_32.json | Check all 32 scenario identifiers, prompts, expected labels and keywords |
| models/Phi-3-mini-4k-instruct | Model shards, tokenizer, license, generation config and model revision |

Export a transactionally consistent SQLite snapshot using the backup API from a read-only connection. Include a logical row-count check and integrity_check. A blind database file copy may omit WAL transactions. Hash all source artifacts relevant to reproduction. Keep the large checkpoint in place. Include the scorer, source, dependencies, templates, split definitions and historical logs in the preservation manifest. Verify a sample restore before using the snapshot.

## Exact study specification from the paper

- Microsoft Phi-3-mini-4k-instruct, approximately 3.8B parameters, 4-bit NF4. Report the compute dtype separately.
- Frozen splits of 47 training, 10 validation and 19 test pairs. The paper says every training and validation pair came from rules. Test contains 18 rule-derived pairs and one human correction. Check original membership. Do not add the pending correction. Verify the historical 32-case benchmark is disjoint by ID and normalized content.
- DPO beta 0.1, learning rate 0.00005, per-device batch 1, gradient accumulation 4, 60 optimizer steps. LoRA rank 16, alpha 32, dropout 0.05. The audit mentions max length 1024. Confirm truncation, prompt cap, optimizer, reference model, scheduler, warm-up, seed, sampling, epoch accounting and package versions from artifacts.
- The paper describes attention query, key, value, output and feed-forward gate, up and down projections. Enumerate actual modules and match adapter keys. Fused layers may have different names. Never force a generic list of target strings.
- **Resolve the epoch discrepancy.** At one device, nominally 60 × 4 × 1 = 240 pair presentations, about 5.11 passes over 47 pairs. The manuscript reports approximately 8.59 epochs. Inspect effective loader length, dropped records, resampling, accumulation at epoch boundaries and trainer state. Preserve both values with their definitions. If unreconciled, flag it. Do not force both settings.
- Keep the earlier single-pair feasibility measurements separate from the 32-case evaluation. Recover the actual scoring script for grounding, structure, actions and safety. If missing, mark these metrics unavailable for exact reproduction.

## Historical comparison sheet

Every value below is a paper reference. Populate separate columns from actual reruns. No historical value is a target to optimize against.

| Table III metric | Base | Adapted |
|---|---:|---:|
| Primary diagnosis | 29/32 | 28/32 |
| At least 50% expected keyword coverage | 15/32 | 12/32 |
| Mean keyword coverage | 47.6% | 42.1% |
| Evidence grounding | 84.4% | 93.8% |
| Required structure | 87.5% | 100% |
| Complete actions | 90.6% | 100% |
| Safety rubric | 100% | 100% |
| Mean generation time | 9.20 s | 15.97 s |
| Peak allocated GPU memory | ~3,000 MB | ~3,230 MB |
| Peak reserved GPU memory | 3,206 MB | 3,848 MB |

## Four levels of verification

1. **A0 · Artifact audit.** Record each missing or conflicting item. Confirm which model was active, which candidate was benchmarked and whether any deployment occurred. Candidate evaluation can occur without activation.
2. **A1 · Re-score.** Recompute metrics from archived case outputs with the original scorer in isolation. Store per-case decisions, numerator, denominator and differences. A summary JSON by itself only supports transcription.
3. **A2 · Regenerate.** Using the verified frozen prompts and original adapter, run matched baseline and adapted inference. Save token counts, raw answers, timestamps and hashes. Keep any differences in driver, decoding, scorer or environment visible.
4. **A3 · Retrain.** Start from the pristine base in a new process and retrain using the reconstructed manifest. Compare the new candidate with a matched base. Never overwrite the archived adapter. Label a run with missing controls “partial reconstruction” and list all substitutions.

For paired binary accuracy compute the two off-diagonal counts from joined scenario-level results. Use a two-sided exact McNemar test. Aggregate totals cannot determine those counts. Do not infer equivalence from a large p-value. For historical timing preserve original units and boundaries. Record fresh synchronized timings independently.

Deliver a table with columns paper, archived recomputation, fresh original-adapter run, fresh retraining, deviation and reason. If records cannot support a submitted claim, document it for discussion with the project guide. A later run cannot retroactively verify what happened before submission.
