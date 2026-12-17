# Verification, release and evidence

## Test matrix

| Check | What to execute | Required evidence |
|---|---|---|
| T01 · P01 | Interrupt a fixture job, restart twice | One surviving job record, no duplicate writes, clear resume decision |
| T02 · P02–03 | Run identical seeds twice, mutate hidden labels only and shuffle file paths | Matching signal hashes and unchanged model requests |
| T03 · P04–05 | Replay known units, gaps and insufficient evidence | Valid citations or explicit uncertainty. Invalid format retained as a failure |
| T04 · P06–07 | Like, acknowledgement, question, evidence-free assertion, conflict and genuine contrast | No fabricated pair, no unreviewed or held-out export |
| T05 · P07 | Mutate a frozen row, reuse a run in another split | Digest mismatch and leakage rejection |
| T06 · P08 | Train a tiny isolated fixture and reload in a new process | Frozen base unchanged, trainable tensors changed, fresh logits checked |
| T07 · P09 | Score a known preference, reverse it, mask the prompt and try stale data | Gradient sign reverses, masked tokens excluded, stale policy rejected |
| T08 · P10 | Hand-score a tiny example with discordant pairs, one malformed response and a tie | Correct denominators, discordances and missingness |
| T09 · P11 | Attempt a bad hash, simulated failed activation and valid rollback | Previous active ID remains or is restored and the probe succeeds |
| T10 · P12 | Disconnect networking with user control and run the local sequence | Local logs, blocked external attempts if any and measured results |
| T11 · P13 | Invoke a toy non-CNC evidence source | Core exports pairs and scores without importing CNC |
| T12 · P14 | Open two browsers, refresh during a job, pause replay, cancel training | Accurate states with no duplicate GPU work, screenshots at both target sizes |

Each test record needs status, command, working directory, environment, code revision, UTC time, exit code and relative evidence path. Allow passed, failed, blocked and not run. A mock test never establishes GPU capability.

## Deployment policy for the research demo

Freeze promotion criteria before validation. Proposed conservative default for a demo candidate is no new critical unsafe recommendation on the guard set, no loss of validation accuracy versus the active version, successful cold reload and a measured resource fit. Require at least one prespecified benefit and explicit human selection. Display sample size and uncertainty. A candidate that fails remains inspectable. Verify rollback with a fixture even if no research candidate qualifies. Never use the final test set as a promotion gate.

## Evidence bundle

Include an HTML or Markdown report, chart data and figures, split hashes, configuration, source revision, environment lock, scorer definitions, de-identified paired examples where permitted, aggregate annotation counts, resource measurements and failure log. Exclude raw participant identities, personal email, credentials, restricted datasets and full model weights. Provide an index from every figure or table to its run IDs. Verify the bundle opens offline.

### Conclusions template

- What task, population of episodes, hardware and model did we test?
- What changed from baseline, with counts and uncertainty?
- Which findings survived an empty-chat restart and independent episodes?
- How many judgments were genuinely human and whose expertise was represented?
- What did review cost, and what happened under faulty feedback?
- What could we reproduce from the submission? What remains unexplained?
- What would require a different device, more participants or physical validation?

### Primary reading and scope

- [Han et al., Reinforcement Learning from User Feedback](https://arxiv.org/abs/2505.14946) studies product reactions. A positive reaction does not prove a diagnosis.
- [Ouyang et al., InstructGPT](https://arxiv.org/abs/2203.02155) gives a human-ranking and policy-training reference.
- [Hu et al., LoRA](https://arxiv.org/abs/2106.09685) and [Dettmers et al., QLoRA](https://arxiv.org/abs/2305.14314) motivate efficient parameter updates.
- [Rafailov et al., DPO](https://arxiv.org/abs/2305.18290) describes direct optimization on pairs. Add this source to the new bibliography. It is absent from the submitted PDF's 15 references.
- [Ahmadian et al., Back to Basics](https://arxiv.org/abs/2402.14740) motivates the REINFORCE comparator. The human ranking variant is a proposed adaptation.
- [Microsoft Phi-3 model card](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) and [offline Transformers setup](https://huggingface.co/docs/transformers/installation) guide local setup.
- [NIST digital twin elements](https://www.nist.gov/digital-twins/essential-elements) informs the distinction between visualization and physical synchronization.

Verify the full bibliography against publisher records before drafting new work. Record mismatches in a separate errata log. Do not silently edit the submitted files.
