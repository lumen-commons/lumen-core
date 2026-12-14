# LUM-016B — Real CPU classification pilot

Status: locally executed exploratory experiment. Not an LLM benchmark, physical energy measurement, or production router. No claim of superiority.

## Protocol
Use scikit-learn's bundled real handwritten digits dataset (1,797 samples). Stratified splits: 1,078 train, 359 calibration, 360 holdout, seeds 16 and 17. Logistic regression and RBF SVC, separately trained on the same training split. The terms small/large refer to the first and fallback model, not measured parameter sizes. Fixed confidence bins and one-sided exact binomial lower bounds with Bonferroni correction across five bins, conditional on independent calibration examples and stable distribution. The bound concerns first-model accuracy within a bin, not the complete routing policy. Fallback has no calibrated guarantee.

Compare direct inference with each model, a threshold baseline tuned to reach 95% empirical calibration accuracy with minimum escalation, and the calibrated policy. All routes process the same holdout examples. Three randomized interleaved timing repetitions per example, warm models, single-thread BLAS environment, process CPU time including routing. Repetitions are timing measurements only, not additional accuracy samples. Training excluded. No electricity measurements.

## Observed local results (one run)
| Policy | Correct / 360 | Escalation | CPU ms per correct |
|---|---:|---:|---:|
| Logistic regression | 350 | 0% | 0.149616 |
| SVC | 353 | 100% | 0.182140 |
| Tuned threshold | 350 | 0% | 0.146464 |
| Calibrated routing | 354 | 33.33% | 0.209229 |

The calibrated policy accepted only confidence >=0.98 (249/249 correct in calibration; simultaneous lower bound 0.981675). The conventional threshold selected zero, since the first model already met its empirical target. The calibrated policy was approximately 14.9% slower per correct result than direct SVC. Extra accuracy is descriptive, not a statistically established improvement. The fixed split is small; digit examples may share writers. No paired significance claim, no repeated independent holdout, no comparison with published LLM routers. Timing depends on hardware and software.

## Reproduce
Optional research dependencies: numpy, scipy, scikit-learn (local scikit-learn 1.8.0).
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m lumen.adaptive_compute_real
```
On Windows set the two environment variables separately before invoking Python. Does not require network or external model downloads once dependencies are installed.

## Decision
Efficiency hypothesis failed in this environment. Routing must account for the full marginal cost of the gate and fallback, not merely the fraction of tasks escalated. Do not deploy. Next: test inexpensive pre-inference features or reuse of already-computed confidence; collect real LLM results using existing local Ollama/llama.cpp infrastructure; use fixed independent calibration and holdout and compare cost-aware baselines. No LLM server or installed weights were available in the execution environment for this pilot. Retain the negative result.
