# LUMEN Commons

**Preserve knowledge. Empower humanity. Protect the Earth.**

LUMEN is an experimental, open-source infrastructure for preserving freely distributable human knowledge through voluntary participation. Access should remain free of charge; the project does not claim that operating a network is costless.

## Genesis: LUM-001

The first experiment simulates five storage peers on one machine using independent directories and SHA-256 content addresses. Each of 100 synthetic documents is placed on three distinct peers. The harness exhaustively checks every two-peer outage and detects deliberate corruption. It uses no external services or dependencies.

```sh
python -m unittest discover -s tests -v
python -m lumen.experiment
```

Python 3.10+ recommended. The experiment uses temporary directories and deletes them on exit. It makes no network requests. This is not a P2P network or an LLM; it is a reproducible storage-model test. Energy and real-world availability are not yet measured.

See [MANIFESTO](MANIFESTO.md), [ARCHITECTURE](ARCHITECTURE.md), [GOVERNANCE](GOVERNANCE.md), [CONTRIBUTING](CONTRIBUTING.md) and [SECURITY](SECURITY.md). The existing repository's AGPL-3.0 license applies to code; third-party content requires its own compatible license.

## Network research

- [LUM-002A](research/LUM-002A.md): independent loopback HTTP processes; CI passed. Run `python -m lumen.network_experiment`.
- [LUM-002B](research/LUM-002B.md): isolated IPFS/libp2p containers; three of three verified recoveries in [CI run 46415958074](https://github.com/lumen-commons/lumen-core/actions/runs/46415958074). Run `python -m lumen.ipfs_experiment` with Docker available.

Neither experiment establishes multi-host availability or environmental superiority. Do not deploy the experimental nodes publicly.

## Environmental research

[LUM-003 — The Earth Benchmark](research/LUM-003.md) compares matched logical copies using a single-host resource-overhead proxy, and defines a separate physical wall-energy measurement protocol. Run `python -m lumen.earth_benchmark`. No environmental advantage is claimed without comparable physical measurements.

The first local benchmark found higher distributed process overhead; [recorded results](research/LUM-003.md) are public. [LUM-003C — Adaptive Resource Allocation](research/LUM-003C.md) tests replica placement on synthetic availability traces, including distribution shift. Run `python -m lumen.adaptive_replication`. Physical energy and multi-host availability remain unvalidated.
