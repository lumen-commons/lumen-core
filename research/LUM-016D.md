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
