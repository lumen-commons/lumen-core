# LUM-014A — Computational reuse pilot

Hypothesis: exact prefix reuse can reduce prefill work; an online document-affinity policy may or may not improve on native automatic slot selection. Do not equate reuse with an original algorithm, a better answer, or lower energy.

Three treatments on identical Qwen2.5 1.5B weights and runtime: cold (cache_prompt=false, automatic slot), native resident cache (cache_prompt=true, automatic slot), affinity (cache_prompt=true, explicit slot by exact synthetic document ID, LRU on miss). Two resident slots, 2048 total context, no speculative decoding, cache-ram=0 and no idle-slot offloading for every mode. This intentionally isolates resident KV reuse under equal capacity; it is not a comparison with all llama.cpp caching features enabled. No response memoization, no semantic cache, no persistence, no cross-user data, no network listener beyond loopback.

Three synthetic documents, 12 distinct prompt IDs per round, repeated prefix and changing question; interleaved with more documents than slots. Three cyclic treatment orders, reverse prompts in round 2, fresh server per phase and same unrelated warmup. 108 measured requests, 9 warmups. Default 24 output tokens, greedy, seed 42. CPU-only. Each mode receives identical prompt sequence per paired round. A fixed synthetic workload is not a representative holdout. Exact token/text/stop equality checks preservation of the greedy reference, not correctness.

Counters: use timings.prompt_n (n_prompt_processed) and timings.cache_n (n_prompt_cached) from upstream build 13044 d9fdc03b8 server-common.cpp, not tokens_cached. Fail closed if absent. Zero reused tokens required in cold reference. Measure wall request latency, prefill/decode timings, process CPU seconds between post-warmup and last request, and maximum sampled resident working set at request boundaries (not peak RAM), via Windows API or Linux /proc; null if unavailable. No electricity estimate, no sampling or thermal control, no CPU isolation. Phase times exclude startup; result may be affected by OS load.

Predeclared pilot gate: stable cold reference, zero cold reuse, exact output in all 36 requests, at least 1.05x paired wall speedup and fewer processed prompt tokens in every round vs cold. Incremental affinity gate additionally requires at least 1.05x and fewer processed prompt tokens in every round vs native. Failure is a valid result; do not activate any policy or fit router to these observations. A pass requires fresh workload and real energy measurement before claims about efficiency. Prior LUM-013 negative results retained in parent PR.

Run from repository root:
    py -m unittest discover -s tests -p test_reuse_benchmark.py -v
    py -m lumen.reuse_benchmark --server PATH --target MODEL --threads 2 --tokens 24 --out lum-014a.json

No runtime result yet. Raw JSON and logs are local; no automatic upload. Avoid running if insufficient RAM, stop with Ctrl+C if machine pages heavily.
