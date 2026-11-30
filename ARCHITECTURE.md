# Architecture — experimental roadmap

LUM-001: local simulator, fixed five peers, three replicas, trusted manifest, SHA-256 verification. Outages are simulated; no independent hosts, networking, signatures, or adversarial trust model exist yet.

LUM-002: independent processes, then independent devices, using an existing P2P protocol (candidate: libp2p or IPFS/Kubo); verify discovery, replication repair, authenticated metadata, resource quotas, malicious peers and NAT. A content hash proves integrity relative to a trusted manifest, not authenticity.

LUM-003: reproducible central vs distributed benchmark with equivalent durability, bytes served, request volume, availability, and hardware assumptions. Measure incremental Wh, idle baseline, bytes transferred, latency, and estimated emissions with stated factors and uncertainty. Use external power meters where possible. Do not claim environmental benefit from simulation.

LUM-004: local textual search, then semantic retrieval and optional local models with source citations. No training from scratch or paid API required for the initial experiment.

LUM-005: opt-in client with disk, bandwidth and CPU limits, battery pause, no sleep prevention, uninstall and deletion controls. No untrusted code execution; only permitted content. Complete threat model and privacy review before onboarding volunteers.
