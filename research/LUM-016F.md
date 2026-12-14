# LUM-016F — Request-cost and robustness validation

Status: code and pre-result protocol. No outcome claimed. Independent research branch based on main to avoid rerunning the earlier experimental workflows.

Dataset: https://huggingface.co/datasets/SinapisAI/RobustRouteBench, text configuration, pinned revision 03bd3da2c3bb4a998f73d285c8853c721697e3cb. Official 3,000 train / 500 validation / 6,582 test (3,688 standard, 2,894 robust), 63 models. Use bundled BGE-M3 embeddings, aligned model scores and CNY per-request costs. Costs are benchmark records, not independently verified invoices or energy. No live model or paid API calls. Do not redistribute raw data.

Protocol: split official train by source-item hash into fit/calibration (approximately 50/50); official validation is not used. Remove repeated normalized training prompts and test requests with exact normalized text or source-item overlap with retained training rows. Prior benchmarks may share underlying sources, and semantic overlap is not ruled out. Freeze reference as best mean-score fixed model on fit. Ridge and 32-neighbor cosine k-NN use the same supplied embeddings to predict paired quality differences and request costs. Compare fixed, ridge utility, k-NN utility and conservative ridge (cheapest predicted cheaper model satisfying fixed paired-difference threshold, otherwise reference). Freeze candidate thresholds in code; select cheapest calibration policy satisfying a simultaneous empirical Bernstein quality lower bound >= -0.02, otherwise reference. Calibration bound assumes independent stationary rows; group dependence may invalidate it. Report calibration sample sizes and held-out source groups.

Primary gate: on both standard and robust test populations, lower one-sided 98.75% paired source-cluster percentile bootstrap bounds for quality difference >= -0.02 and relative cost saving >=30% (four primary endpoints, nominal joint 95%; bootstrap is approximate, assumes independent source clusters and adequate finite moments). No threshold tuning on test. Report all candidates' selected policies descriptively; no direct statistical superiority test between routers. Source groups approximate dependence, not a proof of independence. Use separate standard/robust results; do not aggregate away robustness failures. Cost and quality are the primary endpoints; no energy, latency or online encoder overhead claim. Generic k-NN is not a reproduction of the published 13 router implementations. Do not compare directly with report nAUC, which uses a different evaluation protocol.

Reproduce:
    python -m lumen.adaptive_compute_robust --self-test
    python -m lumen.adaptive_compute_robust

Dependencies pinned in the CI workflow. Use CPU only. Retain all failures and freeze test after reporting. Main remains unchanged.
