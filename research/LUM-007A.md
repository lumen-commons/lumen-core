# LUM-007A — Heterogeneous Inference Benchmark

Status: prototype; no real inference or physical power results claimed yet.

Hypothesis: a small local model can be profiled consistently on different existing devices, enabling later routing experiments. This is **local inference**, not model sharding, P2P inference or equivalent quality to a larger model.

## Protocol

Install Ollama from https://ollama.com/download on each authorized host. Start the local service (default loopback). Use the same exact model digest, Ollama version, prompt corpus and generation options. The initial candidate is qwen2.5:0.5b; it is a small feasibility model, not a quality target. No paid API or Python package dependency. Model download requires internet. Do not expose Ollama publicly.

    ollama pull qwen2.5:0.5b
    python -m lumen.inference_benchmark --device windows-pc --repeats 3 --out lum-007a-windows.json

Linux: use python3 if needed and a different device label. Run from repository root. Start the server with ollama serve if it is not already running. Tests require no Ollama:

    python -m unittest discover -s tests -p test_inference_benchmark.py -v

Record CPU/GPU, RAM, backend, power mode, concurrent load and whether connected to mains separately, without serial numbers or personal identifiers. Retain raw JSON. Do not compare unlike model digests, configurations or corpus hashes. Warm-up is separate; repeated prompts can benefit from caching. First nonempty text chunk is a proxy for TTFT, not exact token timing. Decode rate is server-reported generated tokens divided by generation duration, not total request throughput. Four exact-match probes and one open response are a smoke test, not statistically meaningful quality evidence. Review open responses manually. Keep all failed trials. COMPLETE means the workload finished, not that quality or energy gates passed.

Gate A: real runs on at least two independent physical hosts with matching digests and options; all trials complete, report raw timings, errors and exact matches. Gate B: separately measure externally metered Wh including idle and active periods, same workload and measurement boundary, enough repetitions for meter resolution. Record actual completed output tokens; divide measured joules by those tokens, never infer from TDP or CPU time. Include client/network costs for subsequent routing comparisons. No energy or carbon advantage inferred from this pilot.

Next: validate a router against a static baseline on matched workloads; only then investigate cross-device model partitioning. Keep smartphone support separate until an appropriate runtime is validated.

API references: https://docs.ollama.com/api/generate and https://docs.ollama.com/api/tags.
