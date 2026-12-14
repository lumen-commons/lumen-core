# LUM-016A — Adaptive Compute (ARIS exploratory prototype)

Status: synthetic software experiment only. No live integration, physical energy claim, or novelty claim.

## Method
For each of three known synthetic workload groups, estimate success for each of three fixed actions from 30,000 independent simulated calibration requests (seed 101). Apply simultaneous one-sided Hoeffding lower bounds (nine candidates, alpha=.05) and choose the least mean simulated cost action with lower bound >=.95; otherwise abstain. Assumptions: independent stationary requests within group, fixed candidate definitions, fully observed counterfactual outcomes. Abstention counts as failure. Costs are arbitrary units; all actions share a synthetic uniform outcome variable and the groups are deliberately separable. The policy is fixed after calibration; no sequential escalation, online learning, real inference, network overhead or drift detection.

Evaluate on separate 10,000-request samples (seeds 202 and 303), the latter with all success probabilities reduced by .10. Compare all fixed single-action policies and a fixed group heuristic.

## Local pilot results
Python standard library; six tests passed locally on the prototype.

| Policy | Nominal success | Nominal cost/success | Shifted success |
|---|---:|---:|---:|
| Small | 73.71% | 1.356 | 62.87% |
| Medium | 93.10% | 3.227 | 82.72% |
| Large | 99.79% | 9.031 | 89.36% |
| Fixed heuristic | 99.07% | 4.316 | 88.69% |
| Learned policy | 99.07% | 4.316 | 88.69% |

Cost per success is 52.2% below always-large but quality is lower by 0.72 percentage points. The learned policy exactly matches the fixed heuristic, so superiority is not demonstrated. Under shift the risk target fails; no claim of distribution-free protection. Unit tests are mechanical checks, not independent evidence of efficacy. Calibration and holdout are independent pseudorandom samples of a designed synthetic environment.

## Reproduce
```sh
python -m unittest discover -s tests -p test_adaptive_compute.py -v
python -m lumen.adaptive_compute
```

## Next gate
Use real independently collected task outcomes across models and hardware, frozen task features and separate calibration/holdout; compare a tuned static heuristic and existing learned routers. Measure end-to-end wall energy and latency including routing overhead, failures and retries. Design a shift/invalidation protocol before activation. Only extend to sequential value-of-computation decisions after the one-shot baseline is evaluated. Proposed gate: >=30% lower energy per successful task versus a strong quality-matched baseline, quality noninferiority margin predeclared, uncertainty reported; not a measured result. Do not merge or deploy this pilot as a production policy.
