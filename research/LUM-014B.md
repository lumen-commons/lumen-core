# LUM-014B — Private two-endpoint cache-aware routing

The LUM-014A pilot observed lower prefill work with native resident KV reuse, but no advantage from a local custom affinity policy and four token divergences. This pilot tests request placement across two resident servers rather than inventing another decoder. Both policies use native KV caching. No token splitting or distributed layers.

- Two dedicated single-slot llama-server instances, CPU-only, 2 threads each, context 1024, cache RAM disabled, build 13044 d9fdc03b8 and exact same Qwen2.5 1.5B GGUF SHA-256 from LUM-014A.
- Coordinator sends sequential requests through loopback ports 18731 and 18732. Second host reached through operator-established authenticated SSH tunnel; do not expose llama-server publicly or on LAN. Only trusted synthetic data; no personal information. No persistent service.
- Baseline alternates nodes; cache-aware uses document affinity when the group was last successfully served on that node, otherwise alternates misses. No future information. No queue, network cost predictor or fault recovery yet. Measured end-to-end times include the tunnel when present.
- Twelve new synthetic factual queries with different reference numbers, 3 documents, seeded interleaving, 2 AB/BA rounds, 48 measured requests. Same sequence per paired round, reverse sequence in second round. Both slots erased before each phase; first request on each node must report zero reuse. Preflight checks slot separation but cannot verify physical identity or remote hashes. Dedicated servers only: caches will be cleared.
- Score the entire trimmed answer against the expected number, allowing one final period. Both policies must achieve 12/12 each round. Also require >=1.05x paired wall speedup and fewer prefill tokens each round. Exact token/content/stop matches diagnostic only; not a broad semantic equivalence test. Unsuccessful or missing counters fail closed. No result or energy claim yet.
- Only a two-host operator-declared run is a physical pilot. Same-host run is a software integration check, not physical evidence. No concurrent scheduling, CPU/RAM counters or electricity instrumentation yet. Do not recruit volunteers or deploy this as a service. Verify actual same model and build on both consoles. Report topology and hardware separately without identifying information.

## Setup

Download the branch on both Windows PCs (Python and the pinned llama.cpp CPU build and model must be present). From its root:
    py -m unittest discover -s tests -p test_distributed_cache_benchmark.py -v

On first and second PCs separately, start a dedicated node with local paths:
    py -m lumen.distributed_cache_benchmark serve --server PATH --target GGUF --port 18731 --log node.log

On first PC, open another terminal and establish a tunnel to second PC, after SSH server and verified host key have been configured by the operator:
    ssh -N -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=yes -L 127.0.0.1:18732:127.0.0.1:18731 USER@PEER_IP

Never bypass SSH host key verification. No automatic SSH/firewall changes. Keep both node windows and tunnel running. In a third terminal at the repository root:
    py -m lumen.distributed_cache_benchmark run --topology operator-declared-physical --dedicated-nodes --out lum-014b.json

If only one physical host is available, defer the physical run rather than force two large models into low free RAM. For a sufficiently provisioned single host, serve the second node on 18732 instead and label the run single-host. Ctrl+C stops the coordinator and separately stops the node processes. Retain reports/logs; fresh filenames on retry. Electricity protocol remains separate.
