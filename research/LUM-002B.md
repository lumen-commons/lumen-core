# LUM-002B — The First Distributed Network

**Status: implementation submitted; execution pending.**

## Research question
Can an independently initialized IPFS reader retrieve verified objects from a second node after the original publisher stops, without a public gateway or central storage service?

## Method
Run from the root with Python 3.10+ and Docker:

    python -m lumen.ipfs_experiment

The harness pulls the explicit Kubo v0.43.1 image, records its image ID, creates an internal Docker network, generates a fresh private swarm key, removes public bootstrap peers and uses explicit libp2p connections. No host ports are published. A publisher adds three synthetic objects (one above 256 KiB); a second node retrieves and pins them. The publisher stops. A third, fresh node starts and obtains the same objects from the replica. Exact byte equality and recursive pins are checked. Containers and anonymous data volumes are removed on exit. Docker image caching may remain.

## Acceptance
Three of three verified retrievals, publisher stopped, reader created after outage, replica pins verified. Record application payload sizes, per-object SHA-256 and retrieval latency. The random fixture nonce prevents accidental reuse across experiments. No energy or carbon numbers are reported without measurements.

## Scope and risks
This is genuine libp2p communication between separate containers on **one physical host**, not evidence of multi-host durability or autonomous discovery. The harness directs replication and discovery; no public node client is provided. Docker CPU and memory ceilings are lab safeguards, not validated volunteer quotas. The initial image download is external; the experiment network is internal. Do not use personal or copyrighted data. The ephemeral swarm key is visible to local Docker administrators while containers exist.

Kubo is a candidate research dependency, not a permanent commitment. The upstream release notes state that Shipyard maintenance ended September 30, 2026; assess ongoing community maintenance, security and alternatives before any public deployment. See https://github.com/ipfs/kubo/releases and https://docs.ipfs.tech/install/run-ipfs-inside-docker/.

## Follow-up gates
- Run on two or more physical hosts on a trusted LAN with explicit consent and separate storage; keep RPC bound to localhost, do not expose ports publicly.
- Test restart persistence, network partitions, loss of a replica, repair, resource budgets and authenticated manifests.
- Compare measured incremental wall-power and total network traffic against an equivalently durable centralized baseline (LUM-003).
- Do not onboard volunteers until threat modeling, privacy, licensing and resource controls are validated.
