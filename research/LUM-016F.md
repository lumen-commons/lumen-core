# LUM-016F — Request-cost and robustness validation

Status: code and pre-result protocol. No outcome claimed. Independent research branch based on main to avoid rerunning the earlier experimental workflows.

Dataset: https://huggingface.co/datasets/SinapisAI/RobustRouteBench, text configuration, pinned revision 03bd3da2c3bb4a998f73d285c8853c721697e3cb. Official 3,000 train / 500 validation / 6,582 test (3,688 standard, 2,894 robust), 63 models. Use bundled BGE-M3 embeddings, aligned model scores and CNY per-request costs. Costs are benchmark records, not independently verified invoices or energy. No live model or paid API calls. Do not redistribute raw data.

Protocol: split official train by source-item hash into fit/calibration (approximately 50/50); official validation is not used. Remove repeated normalized training prompts and test requests with exact normalized text or source-item overlap with retained training rows. Prior benchmarks may share underlying sources, and semantic overlap is not ruled out. Freeze reference as best mean-score fixed model on fit. Ridge and 32-neighbor cosine k-NN use the same supplied embeddings to predict paired quality differences and request costs. Compare fixed, ridge utility, k-NN utility and conservative ridge (cheapest predicted cheaper model satisfying fixed paired-difference threshold, otherwise reference). Freeze candidate thresholds in code; select cheapest calibration policy satisfying a simultaneous empirical Bernstein quality lower bound >= -0.02, otherwise reference. Calibration bound assumes independent stationary rows; group dependence may invalidate it. Report calibration sample sizes and held-out source groups.

Primary gate: on both standard and robust test populations, lower one-sided 98.75% paired source-cluster percentile bootstrap bounds for quality difference >= -0.02 and relative cost saving >=30% (four primary endpoints, nominal joint 95%; bootstrap is approximate, assumes independent source clusters and adequate finite moments). No threshold tuning on test. Report all candidates' selected policies descriptively; no direct statistical superiority test between routers. Source groups approximate dependence, not a proof of independence. Use separate standard/robust results; do not aggregate away robustness failures. Cost and quality are the primary endpoints; no energy, latency or online encoder overhead claim. Generic k-NN is not a reproduction of the published 13 router implementations. Do not compare directly with report nAUC, which uses a different evaluation protocol.

Reproduce:
    python -m lumen.adaptive_compute_robust --self-test
    python -m lumen.adaptive_compute_robust

Dependencies pinned in the CI workflow. Use CPU only. Retain all failures and freeze test after reporting. Main remains unchanged.


## External replay results — 2026-12-14

Successful CI run [49386591231](https://github.com/lumen-commons/lumen-core/actions/runs/49386591231), including three self-tests and artifact upload. 1,445 fit, 1,441 calibration, 6,468 test (114 overlapping test requests removed); 63 models and 88 candidate policies. Reference: google-gemini-3.5-flash. All selected families used reference exclusively on both populations.

| Population | N | Mean reference and routed score | Recorded CNY per request | Relative saving |
|---|---:|---:|---:|---:|
| Standard | 3574 | .59987588 | 1.80738931 | 0% |
| Robust | 2894 | .55961202 | 1.79449432 | 0% |

Primary gate false. The quality delta is exactly zero because all policies select the same model. No evidence that adaptive routing preserves quality under perturbation while saving cost; no proof that all alternative policies are infeasible. Calibration sample size, multiplicity penalty, feature quality and candidate family may constrain selection. These are hypotheses, not established causes. Recorded benchmark costs exclude encoding and router overhead and are not independently validated. The source group identifiers were unique within each test population; this does not prove independence. No physical energy measured.

## Decision
Freeze the holdout. Park the current ARIS pre-inference routing research line rather than repeatedly changing benchmarks or weakening the target. Reopen only with materially new evidence: a demonstrated feasible quality/cost frontier on development data, independent adequate calibration, and a fresh held-out evaluation including routing overhead. Preserve negative results. Prioritize a controlled physical measurement of exact computational reuse against native caching and matched workloads (see LUM-014B), with wall energy and latency measured before making sustainability claims. No merge or deployment.