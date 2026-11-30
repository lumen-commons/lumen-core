# LUM-006A — The Intelligent Network

Status: implementation submitted, CI pending.

Research question: does clustering improve application-level replica selection relative to direct constrained scoring, after accounting for fit/assignment and routing overhead?

Policies: random, round robin, shortest latency, least loaded, LARE direct score, Lloyd K-means + LARE, MiniBatchKMeans + LARE, and official FAISS NumpyEmeans + LARE. See Bessa et al., 2026, [e-means](https://arxiv.org/abs/2611.09501), [official implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means). No third-party algorithm is reimplemented or presented as original LUMEN research.

Run on CPU with Python 3.12:
    python -m pip install -r requirements-routing.txt
    python -m lumen.routing_experiment

Default: 2,048 simulated nodes, 64 objects, 128 eligible-by-inventory replicas per object before consent/sleep/load filters, 300 requests per scenario and seed, 3 seeds and 3 scenarios (stable, congested and distribution shift). Every policy sees identical inventory, current telemetry and hidden per-request transient failure outcomes. Up to three attempts; no waking nodes, no nonconsenting or overloaded nodes. Fixed weights for normalized latency, load, historical failure risk and inverse bandwidth (0.40, 0.25, 0.25, 0.10). No energy weight without data.

Clusters fit initial features only; labels and centroids freeze during evaluation. Cluster candidates use the two lowest-cost centroids; current telemetry ranks eligible members. If fewer than three eligible candidates remain, expand to the full remainder. All policies use a content inventory and full eligibility check; this first prototype does NOT reduce those checks or model distributed routing-table maintenance. It may reduce score evaluations only. Report fallback frequency and stale-cluster degradation. The direct baseline has access to the same current telemetry.

Metrics: completion, failed attempts, simulated P95 successful latency (report alongside completion to avoid survivorship bias), elapsed model time, delivered payload, node concentration, eligibility checks, score evaluations including centroid scoring, measured local decision CPU/wall time and fit+assignment CPU/wall time, and total router CPU. No measured congestion, network traffic, actual Internet routes, physical energy or real failure-domain durability. No adaptive retraining, dynamic queue, physical device, graph relays or semantic routing in this experiment.

Predeclared decision gate: against direct LARE, require no reduction in completion rate greater than 0.5 percentage points, no increase in median trial P95 successful latency greater than 5%, and lower median total router CPU (including fit and assignment), in every scenario. Otherwise retain direct LARE as default candidate and report negatives. This is a descriptive pilot with three seeds, not a significance or production claim. K-means implementations use different documented iteration budgets; this is an application benchmark, not a controlled replication of the e-means paper. Timing includes index filtering and sorting but excludes simulated serving and telemetry generation; real telemetry maintenance must be measured later. Pin primary dependency versions; transitive dependencies are not fully locked.

Future gates: larger replica directories, real consented telemetry, fresh versus stale centroids, independent holdouts, repeated fit costs, distributed index maintenance, actual libp2p transfer, fairness and physical energy. Do not deploy routing policy or claim environmental benefits from simulation.
