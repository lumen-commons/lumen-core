# LUM-013B — Windows pilot results (2026-12-07)

Recalculated from the operator-provided complete JSON; not an independent rerun or raw archive. Runtime build 13044 d9fdc03b8; target SHA256 c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515; two CPU threads, 1024 context, 64 maximum output tokens, lookup 12, draft length 4, minimum hits 1. Three cyclic rounds, eight previously used synthetic prompts, 72 completed requests.

| Mode | Wall seconds | Decode seconds | Prompt seconds | Tokens | Exact matches | Median paired speedup |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 101.271654 | 69.582255 | 31.061113 | 1458 | 24/24 | 1 |
| Simple | 88.703180 | 71.337574 | 16.738685 | 1458 | 24/24 | 1.037817 |
| Map-K | 110.525626 | 77.520359 | 32.322919 | 1458 | 24/24 | 0.876614 |

All token IDs, text and stop types match the paired reference, including the previously divergent Portuguese prompt. No claim about semantic correctness or sampling distributions. Both exact speed and complete telemetry gates fail for both speculative modes. Simple has no positive reported draft count; all 24 counters absent. Map-K records 252 proposed, 221 accepted (87.70% among reported counts), with counters present in 15/24 requests. Copy tasks account for 200/200 accepted proposals; code 3/24; Portuguese reasoning 3/12; summary 15/16. Nine Map-K requests have missing counters, not imputed zeros. High observed acceptance is not evidence of lower total cost. Map-K decode time is 11.41% higher than baseline and Simple 2.52% higher.

Paired wall times (baseline/simple/map) by round: 43.389/29.413/28.282; 28.532/31.010/48.762; 29.350/28.280/33.481 seconds. Prompt processing varies substantially, especially in the first baseline phase (20.056 s vs 5.236 and 5.769 s later) and second Map-K phase (20.471 s). Cause unknown; do not attribute wall-time differences solely to the decoder. No measured electricity. Do not select either N-gram policy or fit an adaptive controller using these results. Retain the conventional baseline. Next distinct experiment, if sufficient host memory is available: matched 1.5B target, 0.5B draft, paired conventional and draft-model speculation. Otherwise prioritize physical network and energy validation. Do not compare the different target to 0.5B as if matched. No further N-gram tuning without a specific bottleneck and independent validation corpus.
