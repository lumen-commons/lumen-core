# LUM-006B — Resilient Adaptive Routing

Experimental continuation of LUM-004C (PR #9). Based on the supplied Windows pilot: median 29.92 ms with three nodes, 2052.72 ms with one offline, 4051.33 ms with two offline. These are local loopback measurements, not WAN measurements.

Uses minimal inventory-cover selection on three peers, parallel requests in each wave, fallback to remaining eligible replicas, socket timeouts based on EWMA of successful requests (100–500 ms, initial 500 ms), and a two-second circuit breaker. Recovery probes are on-demand after cooldown, using a real search request (no background heartbeat). A trusted discovery update supplies a changed port after restart; discovery itself is not automated. All accepted records/vectors are checked against the trusted manifest, exact ranking and deduplication preserved. Uncontacted nodes are not assumed healthy; coverage is an inventory claim, not proof of completeness. Socket timeout is not a strict end-to-end deadline. No public network, no background processing, no real LARE score integration yet. Set-cover exhaustive enumeration is only for a tiny pilot, not a scalable algorithm.

Tests: deterministic injected transport for failure, fallback, warm skip, cooldown recovery, two losses and tampered response. Real-model experiment starts three subprocesses and physically stops/restarts selected processes. Report first detection separately from warm queries; timing includes routing, HTTP and verification but excludes model inference. The test intentionally adjusts selection preference if the first request after stopping a peer did not actually contact it, and records those attempts. Gates: preserve exact results under one loss, skip known failed peer on warm queries, recover automatically after a trusted endpoint update and cooldown, disclose partial coverage after two losses, median warm failure latency below 100 ms. Report every gate even if false; no production claim or energy measurement.

Run:
    python -m unittest discover -s tests -p test_resilient_routing.py -v
    python -m lumen.resilient_routing --out lum-006b.json

Requires the same MiniLM environment as LUM-004B/C. Reuse an existing cache with --root pointing at the LUM-004C cache directory if desired. Prior PR #9 remains unmerged; this PR is stacked on that branch to avoid duplicate changes.
