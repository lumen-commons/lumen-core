# LUM-016E — Conservative paired quality gate

Status: implementation and preregistered exploratory protocol; results not yet observed.

Use RouterBench (Hu et al., arXiv:2403.12031), via Wikit/RoutingCompendium-perf (revision 5653447076b8138752957f0c1f8e69841ae52197) and Wikit/RoutingCompendium-cost (revision 1610c06beb739c969d3c6dc6dc49781a0fd37445); cite also Varangot-Reille et al., Findings EMNLP 2026, https://aclanthology.org/2026.findings-emnlp.2428/. Do not redistribute raw prompts. Use native [0,1] scores; reject unrecognized scales rather than fit a scaling on test. Reject malformed panels, remove all ambiguous exact duplicate prompt groups and all normalized exact matches to prior xRouteBench train/test prompts. Semantic near-duplicates and shared underlying benchmark sources remain possible. Deterministic SHA-256 prompt split 50% fit/25% calibration/25% test; test is new to this project, not a fully independent population replication.

Costs are a standardized price proxy: mean of listed input/output USD per million tokens, equivalent to a hypothetical equal input/output token mix with the same total length for every request. No actual output lengths, runtime expense, latency or joules are measured. Exclude no model based on test outcomes; require all 11 models and finite positive prices. Freeze strongest fixed model by fit score. TF-IDF ridge predicts paired score differences relative to it; safe candidate chooses cheapest strictly cheaper model whose predicted paired difference exceeds one of nine fixed thresholds; otherwise reference. Comparators: fixed models, previous-style learned utility, length buckets, deterministic random mixing of cheapest and reference. All families use the same calibration risk gate and price proxy. No claim these are exact implementations of published routers.

For each candidate, paired score delta lies in [-1,1]. Use one-sided empirical Bernstein lower bound (Maurer-Pontil bounded sample variance form after rescaling, with Bonferroni alpha=.025/number of candidates) on calibration. Assumes independent, identically distributed calibration queries conditional on fitting; related questions or domain shift can invalidate it. Fixed reference has exact zero difference. Choose cheapest qualifying policy within each family, or reference when no candidate qualifies. No test tuning. Primary test gate is paired score lower bound >= -0.02 and price-proxy savings lower bound >=30%, both at one-sided alpha=.025, joint nominal 95%; other families' results descriptive. The price savings bound rescales observations into [-1,1]. Gate applies to average quality, not individual safety. Keep results even if negative, no threshold relaxation, no subsequent redesign against this test. Batch TF-IDF time excludes online overhead. Strong published router comparisons and real energy measurement remain separate.

Reproduce with four pinned parquet files and numpy/pandas/scipy/sklearn/pyarrow:
    python -m lumen.adaptive_compute_conservative --self-test
    python -m lumen.adaptive_compute_conservative --perf perf.parquet --price price.parquet --previous-train previous-train.parquet --previous-test previous-test.parquet

CI stores aggregate results only. Main remains unchanged.


## Pre-result input correction (2026-12-14)
The first CI run [49385586990](https://github.com/lumen-commons/lumen-core/actions/runs/49385586990) passed three self-tests and downloads, but aborted in price parsing before any policy evaluation. The pinned cost table triggered the generic unexpected pricing check. The dataset card (https://huggingface.co/datasets/Wikit/RoutingCompendium-cost) documents both a dictionary of token prices and scalar model parameter counts in billions, with a specific conversion schedule. The parser now supports the documented scalar conversion as a standardized price proxy (not a measured price); consistent repeated prices are accepted, conflicting ones still fail. This extends the input protocol before any observed policy scores, without altering splits, quality thresholds, model set, calibration, or decision gate. Actual cause of the initial error (scalar or duplicate) is not yet isolated. Retain the original failed run. No results claimed.


## External replay results — 2026-12-14
Successful CI run [49385833901](https://github.com/lumen-commons/lumen-core/actions/runs/49385833901), all steps completed including three self-tests and artifact upload. 17,906 fit, 8,949 calibration, 8,831 test prompts; 45 candidates, 11 models. Thirteen duplicate prompt groups removed, zero exact normalized matches to prior prompts. Shared underlying tasks, near-duplicates and dependent examples remain possible.

| Policy | Mean score (%) | Price proxy saving (%) | Quality delta lower bound (percentage points) |
|---|---:|---:|---:|
| Reference GPT-4-1106-preview | 79.0426 | 0 | 0 |
| Fixed (reference) | 79.0426 | 0 | 0 |
| Length (reference) | 79.0426 | 0 | 0 |
| Mix (reference) | 79.0426 | 0 | 0 |
| Utility lambda=.03 | 79.1077 | 10.1763 | -0.6953 |
| Conservative threshold=-.02 | 78.8840 | 14.9473 | -0.9103 |

Primary conservative policy: point delta -0.15853 percentage points, calibration lower bound -1.25976 pp, test savings lower bound 13.8398%, 77.579% reference routes (6851/8831). Quality noninferiority gate passes under the stated IID assumptions; savings gate fails (reference_gate_met=false). No direct superiority test versus the utility policy, no published router comparison. Batch gate time .74849s, excluding deployment overhead. Prices are standardized proxy values, including model parameter count conversions where supplied, not verified historical or current API rates; the reference proxy is 0.30 per million standardized tokens, not an actual GPT-4 price. Do not equate savings with realized financial or energy savings.

Input SHA-256: perf 24dd2371b6cffb2aa4a7ac19054b1610bda7573a101d4e49c9cd041ff1091e71; price dd4a8f247d37538cb117dabb75b55e501d02a99fb26e13672dd8102687d56668; previous train 6ae53d6b619396271e345a242bd32c253fc9796a45a75d3c122ad74843f8a7ef; previous test cc7f33f03298c734c1f4b3c380d8d9b84dc8723eb0d08f850de033d2645778f4.

Decision: retain conservative candidate as research only, freeze holdout, do not relax targets or merge. Prioritize a verified per-request cost/energy dataset and paired comparison with established routing methods, including domain-shift checks, before optimizing further. No claim of scientific novelty or deployment readiness.