# LUM-007B — Cache-aware inference routing (simulation)

Status: experimental simulation. No live routing or energy results.

LUM-007A measured the same model digest, Ollama 0.40.19 and corpus on Windows and a hosted Ubuntu VM. [Ubuntu run](https://github.com/lumen-commons/lumen-core/actions/runs/47126735213): 15/15 completed, 85.832 ms median first text, 144.548 ms wall time, 85.582 tokens/s median decode, 9/12 strict matches. Long generation: 56 tokens, median 58.179 tokens/s. Windows: 15/15, 244.813 ms, 377.217 ms, 43.955 tokens/s, 9/12. Hardware differs; no OS superiority claim.

Calibration constants are approximate summaries of the small observed workload: short partial-cache first-text latency about 332/112 ms, near-full cache about 57/21 ms, short decode about 48/86 tokens/s, long first-text about 243/85 ms and long decode about 31/58 tokens/s (Windows/Ubuntu). They are not independent validation or physical energy measurements. Output lengths, arrivals, network RTT, prefix locality, eviction, and noise are synthetic. Long requests do not receive cache discounts, and clear the single-slot prefix estimate.

Compare round robin, workload/network-aware static selection (no queue/cache), least predicted queue with static tie-break, queue-aware predicted completion without cache (ablation), and adaptive predicted completion. Every policy sees the same seeded arrivals and counterfactual per-request/node jitter and eviction. Queue estimates use only assignments and predicted service (cold estimates for cache-blind baselines), not future true runtime; simulated actual FIFO completion is separate. The router assumes the last assigned short prefix is reusable; actual eviction is hidden. No real cache telemetry or online correction. This is intentionally a simplified model of local prefix reuse, not a claim about Ollama cache internals.

Six predefined scenarios include low/high load, no locality, high eviction, remote fast node, and mixed longer generation. Twenty seeds, 300 requests per seed. Report median across seeds of mean, median, p95 and queue latency; paired relative mean-latency improvement versus the best baseline per seed (hindsight benchmark); report losses and ties. No threshold tuning on these outcomes. A loss is evidence against the assumed policy in that scenario, not a reason to hide it. All raw scenario/seed aggregates are retained.

Run:

    python -m unittest discover -s tests -p test_inference_routing.py -v
    python -m lumen.inference_routing --out lum-007b.json

Next gate: independently calibrated live multi-endpoint experiment, randomized warm/cold trials, real network and queue telemetry, actual prefix-cache state or explicit uncertainty, fixed workload and baseline comparison. No inference energy claims until externally measured. The hosted Ubuntu VM is not a permanent peer and is not the independent physical host required by LUM-007A.
