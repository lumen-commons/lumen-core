# LUM-013C — Draft-model Windows pilot (2026-12-07)

Operator-supplied lum-013c.json analyzed in full; not independently reproduced. The experiment field says LUM-013B because the same harness was used; this report identifies the distinct draft-model run as LUM-013C. Runtime build 13044 d9fdc03b8; target SHA256 183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4 (operator's Qwen2.5 1.5B); draft c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515 (Qwen2.5 0.5B). CPU-only, 2 threads, 1024 context, 64 maximum output tokens, draft maximum 4, N-gram lookup 12 and hits 1. Three cyclic rounds, eight reused synthetic prompts, 72 completed requests.

| Mode | Wall seconds | Decode seconds | Prompt seconds | Tokens | Exact matches | Median paired speedup |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 187.957189 | 143.398690 | 43.909667 | 1536 | 24/24 | 1 |
| N-gram Simple | 197.150326 | 151.214349 | 45.217830 | 1536 | 24/24 | 0.953569 |
| Draft-model | 370.496135 | 309.098162 | 60.670374 | 1536 | 24/24 | 0.498533 |

Draft-model acceptance: 1077/1695 (63.54%); all 24 counters present. Wall time +97.12%, decode time +115.55%. Per-prompt draft wall-time ratios vs baseline: copy_en 1.478, copy_pt 1.676, code 1.562, structured 2.085, reason_en 2.154, reason_pt 2.287, summary 2.184, creative 2.366. Even 150/150 acceptance on English copy does not yield a speedup. Draft slower for every prompt in aggregate and every paired round. N-gram counters absent, not proven zero. All output token IDs, text and stop types match the respective baseline. Baseline repeatable. Both speed gates fail. No general quality equivalence or measured electricity; all outputs hit the 64-token cap, several do not fulfill instructions or contain factual errors. Memory pressure, CPU bandwidth and detailed draft/verification timings not instrumented; causal attribution not established.

Decision: retain conventional generation, no speculative deployment or adaptive-controller fitting on these observations. Stop local speculative tuning on this hardware without new material evidence. Next priorities: controlled hardware/resource profiling, physically separate node tests and electrical measurements; use new workload and appropriate instruction template for future task-quality assessment. Remote inference routing or distributed drafting must be measured independently; neither is implied to be faster by these results. Original JSON retained by operator; no raw archive committed in this change.
