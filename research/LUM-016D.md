# LUM-016D — External LLM validation

Status: replay harness implemented; four local mechanical fixture tests passed. Real benchmark execution not yet verified. No result or efficiency claim.

## Frozen protocol
Dataset: https://huggingface.co/datasets/ulab-ai/xRouteBench at revision ea4b6e1b29d9a734f55f0a637baf326bad6aa681. Generic split: 4,487 official training prompts and 3,729 official test prompts; 18 candidates. Source: Feng et al., LLMRouter (arXiv:2608.06867). Obtain three Parquet files (llmrouter_generic/train.parquet, llmrouter_generic/test.parquet, llm_candidates/train.parquet). Check dataset license before redistribution; do not commit raw prompts or outputs.

Normalize whitespace, hash prompts, discard incomplete/ambiguous panels, remove exact normalized overlap from official test, and report attrition. This does not detect semantic near-duplicates. Split official training into fit/calibration by deterministic prompt hash. Fit TF-IDF and ridge estimates of score and estimated monetary cost per model using only fit prompts and labels. Compare fixed models, simple length-bucket policy, and learned utility score (predicted quality minus lambda times normalized predicted cost). Freeze eight lambda values. Select cheapest empirical calibration policy within two absolute score points of the strongest fixed model identified on fit data. Do not select on test. On test report recorded score, estimated API price from recorded token counts, mean recorded latency, and paired bootstrap intervals. Quality is mean heterogeneous task score (not necessarily exact accuracy). Candidate gate: one-sided 97.5% paired percentile lower bounds for score difference >= -0.02 and cost savings >= 30% versus the reference. Bootstrap assumes independent queries; no formal generalization guarantee. Compare against cheaper fixed and length baselines descriptively; passing the reference gate alone is not superiority. Gate overhead is separately timed in batch and not included in recorded cost/latency; no joules or live deployment measured.

## Reproduce
Optional research environment: Python with numpy, pandas, pyarrow, scikit-learn. From repository root:
```sh
python -m unittest discover -s research/tests -p test_adaptive_compute_llm.py -v
python -m lumen.adaptive_compute_llm --train train.parquet --test test.parquet --prices prices.parquet
```
Rename the candidate pricing file to prices.parquet. Output includes SHA-256 of inputs. Use fixed dataset revision and record dependency versions. Local environment could not resolve external dataset host, and direct file transfer failed. Four fixture tests passed: incomplete panel, invalid score, overlap removal, no test-label selection leakage. The fixtures are synthetic and do not establish effectiveness. If external replay fails, preserve the error; do not substitute fixture results. Do not tune against the held-out test after opening it; any redesigned policy needs a fresh benchmark.


## External replay results — 2026-12-14

First run failed on nullable task metadata; task_name/task_id are not used in routing or panel grouping. Corrected validation to require query/model identifiers only, added two regression tests, no changes to fit, thresholds, selection, scoring or decision gate. Successful runs [49384860554](https://github.com/lumen-commons/lumen-core/actions/runs/49384860554) and [49384886712](https://github.com/lumen-commons/lumen-core/actions/runs/49384886712) produced identical substantive metrics; second run completed all steps, including six fixture tests and artifact upload. These are reproducibility checks on the same holdout, not independent replications.

3,336 fit, 1,149 calibration, 3,729 test queries; 18 models; two training panels dropped, zero test panels dropped, zero exact normalized query overlap. Dataset SHA-256 train 6ae53d6b619396271e345a242bd32c253fc9796a45a75d3c122ad74843f8a7ef, test cc7f33f03298c734c1f4b3c380d8d9b84dc8723eb0d08f850de033d2645778f4, prices ba72146533ae68641e382759c90ff5bc53eb903956d4e748b7f3c0111907541f.

| Policy | Mean score | USD per million | Recorded mean latency (s) | Score delta (pp) | Lower 97.5% delta (pp) |
|---|---:|---:|---:|---:|---:|
| Reference: cogito-v2-1-671b | 80.5393% | 457.68 | 2.521 | 0 | 0 |
| Fixed: llama-3.3-70b-instruct-turbo | 71.2793% | 275.39 | 3.397 | -9.260 | -10.589 |
| Length, lambda=.03 | 73.4056% | 54.62 | 3.879 | -7.134 | -8.390 |
| Learned, lambda=1 | 71.9795% | 13.82 | 3.231 | -8.560 | -9.844 |

Learned estimated API cost reduction 96.9802%, lower one-sided 97.5% bootstrap bound 96.8847%. Quality criterion fails, reference_gate_met=false. Mean recorded latency is 28.1% higher than reference. Batch routing computation took 0.198s on second run, not full online request overhead. Heterogeneous task scores, not necessarily classification accuracy. API prices are benchmark metadata, not invoices or energy measures.

## Decision after external evaluation
Do not deploy or claim quality-matched savings, energy benefit or scientific superiority. The calibration selection did not transfer to official test; all three cheaper policies failed quality noninferiority. This motivates investigating calibration/test task-mixture or conditional performance shift on development data, not asserting its cause from aggregate results. Freeze this test as spent; any redesigned candidate needs a new, independently held-out evaluation. No relaxation of the two-point quality margin or 30% savings target. Next experiment should use conservative risk-constrained selection and a fresh benchmark, with stronger published router comparators and measurement of end-to-end overhead. Do not modify main.
