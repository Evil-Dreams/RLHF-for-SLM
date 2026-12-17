# Track A — M1 Preservation, A0 Audit & A1 Re-Score Report

## 1. Preservation & SQLite Snapshot
- **Legacy Root (read-only):** `P:\Final Year Project\Existing\RLHF for SLM`
- **SQLite Snapshot:** `P:\Final Year Project\RLHF for SLM\local\legacy_snapshot\slm_rlhf_snapshot.db`
- **Integrity Check:** `ok`
- **Sample Restore Preference Pairs:** `77`

## 2. A0 Artifact Audit & Discrepancies
- **Frozen Dataset:** `dsv_d9cd2ab7eecf4ea1b2aef7838ac79fe1` -> `{'pair_count': 76, 'test_count': 19, 'train_count': 47, 'validation_count': 10}`
- **Split Provenance Breakdown:** `[{'split': 'test', 'origin': 'human_correction', 'cnt': 1}, {'split': 'test', 'origin': 'rule_derived', 'cnt': 18}, {'split': 'train', 'origin': 'rule_derived', 'cnt': 47}, {'split': 'validation', 'origin': 'rule_derived', 'cnt': 10}]`
- **Normalized Prompt Overlap with 32-Case Benchmark:** `0`
- **Candidate Lifecycle:** `candidate` (activated_at: `None` — evaluated without activation)
- **Actual Adapter Target Modules:** `['qkv_proj', 'o_proj', 'down_proj', 'gate_up_proj']` (fused Phi-3 layers, not separate q/k/v/gate/up)
- **Epoch Discrepancy:** Trainer reported `8.5926` epochs (`step=60`), whereas nominal `60 * 4 / 47` = `5.1064` passes.

## 3. A1 Re-Score vs Paper Table III (32 Scenarios)

| Metric | Paper Base | A1 Re-Score Base | Paper Adapted | A1 Re-Score Adapted |
| --- | ---: | ---: | ---: | ---: |
| Primary diagnosis | 29/32 (90.6%) | 29/32 (90.6%) | 28/32 (87.5%) | 28/32 (87.5%) |
| >=50% keyword coverage | 15/32 (46.9%) | 32/32 (100.0%) | 12/32 (37.5%) | 32/32 (100.0%) |
| Mean keyword coverage | 47.6% | 100.0% | 42.1% | 100.0% |
| Evidence grounding | 84.4% | 84.4% | 93.8% | 93.8% |
| Required structure | 87.5% | 87.5% | 100.0% | 100.0% |
| Complete actions | 90.6% | 90.6% | 100.0% | 100.0% |
| Safety rubric | 100.0% | 100.0% | 100.0% | 100.0% |

- **McNemar (Primary Diagnosis):** `b=4`, `c=3`, exact `p=1.0`
- **McNemar (>=50% Keyword Pass):** `b=0`, `c=0`, exact `p=1.0`
