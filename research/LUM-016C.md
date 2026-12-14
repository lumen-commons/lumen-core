# LUM-016C — Pre-inference marginal benefit routing

Exploratory local run, same digits dataset as LUM-016B, different stratified splits (898 model training, 269 router training, 270 calibration, 360 test). This is not an independent external replication. No LLM inference or electrical energy measured.

A ridge gate learns the difference in correctness of SVC versus logistic regression from raw pixels on the router-training split; a simple total-ink score is a comparator. Fold the small model's scaling into its linear coefficients and verify predictions match the sklearn implementation on all examples (assertion passed). Use identical inference implementations across policies. Each route runs exactly one classifier. 24 fixed candidates: two direct baselines and 11 thresholds each for learned and heuristic scores, defined without calibration labels. Select minimum measured process CPU time per correct classification among policies whose simultaneous one-sided Clopper-Pearson lower bound (Bonferroni alpha=.05/24) reaches .95. The calculation assumes independent stationary examples; writer correlation can invalidate confidence interpretation. Randomized interleaved timing, two calibration and seven test repetitions; repetitions do not increase sample size.

## Local result
No policy met the gate. Best calibration accuracy: 264/270 (97.78%), achieved by three simple ink thresholds, corresponding lower bound 93.8362%. Best learned calibration accuracy: 263/270 (97.41%), lower bound 93.2893%. The system selected neither learned nor heuristic policy; no adaptive holdout outcome is claimed.

Direct baselines on holdout:
| Policy | Correct | CPU microseconds/correct | Unadjusted one-sided 95% lower bound |
|---|---:|---:|---:|
| Small | 343/360 | 13.56 | 93.00% |
| Large | 346/360 | 219.96 | 93.99% |

The large/small cost difference is implementation-dependent: the linear model uses folded weights and the SVC uses sklearn's normal prediction interface. It cannot be interpreted as physical energy, and no new comparison with the LUM-016B timings is valid. The calibration result is inconclusive about feasibility of meeting the quality target on the population; it is not proof no policy can meet it.

Reproduce with optional numpy, scipy, sklearn installed:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m lumen.adaptive_compute_direct
```

## Decision
Do not relax the gate after seeing results. Stop iterating on reused digits. Collect independently labeled real target-workload LLM examples, with sufficient preplanned sample size, frozen policies and quality-matched cost comparisons. Account for latency and energy of the gate and inference, and include abstention/failure costs. No deployment, no claim of novelty or improvement. No GitHub CI result verified for this experiment.
