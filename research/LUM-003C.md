# LUM-003C — Adaptive Resource Allocation

**Status: implementation submitted; results pending CI.**

## Research question

Can training-only placement reduce logical stored bytes relative to fixed five-copy replication while maintaining a 99.5% per-object availability target in an independent synthetic holdout?

The policy is static for each evaluation window, not a deployed dynamic scheduler. It chooses the smallest feasible replica count (3–5) and eligible placements based only on the training trace. If none meets the training target it retains five replicas and flags failure. Every object spans at least three assumed failure domains. No replicas are deleted or real devices contacted.

## Reproduction

    python -m lumen.adaptive_replication
    python -m unittest discover -s tests -v

Five synthetic domains, two nodes each, 40 equal 64 KiB objects. Compare fixed-three, fixed-five and adaptive policies on the same held-out availability trace. Each scenario has 600 training slots and 2,000 independent evaluation slots by default. Stable, intermittent and distribution-shift cases are predeclared. Domain outages are correlated within each pair of nodes; node outages are otherwise independent across nodes and slots. A slot counts as available if at least one assigned replica is online. Uniform object-slot weights are assumed. Report average and worst-object availability, target attainment, replica counts, stored logical bytes, initial copy payload bytes, and per-node concentration. Placement rotates deterministically among eligible combinations. No time-based repair, bandwidth contention, data corruption, demand skew, churn, temporal autocorrelation or capacity constraints are simulated.

## Acceptance and interpretation

Implementation acceptance: reproducible output, distinct-domain safety floor, failure reporting and matched workload. Scientific hypothesis: savings versus fixed-five only count when both policies meet the per-object holdout target. Fixed-three is a lower-storage comparator, not necessarily a compliant baseline. Missed targets and distribution-shift failures must be published; passing unit tests does not establish a successful hypothesis.

The assumed domain floor survives any two domain outages only if remaining assigned nodes are online. It does not imply real-world durability. Object-slot counts share common outages; they are not independent statistical samples. This is a toy model, not an estimate of volunteer-node availability. Bytes are a logical storage/initial copy proxy, not measured disk allocation, network traffic or energy. No carbon or environmental benefit is inferred. Physical measurement and equivalent service requirements remain mandatory.

## Next gate

Obtain consented real availability traces and failure-domain information; test temporal correlation, node churn, repair traffic, disk quotas, privacy and holdout performance under drift. Enforce minimum redundancy and do not remove a copy until replacement integrity is verified. Do not recruit volunteers or claim environmental superiority on these results.
