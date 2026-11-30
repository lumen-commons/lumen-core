# LUM-002A — The First Network

**Status: implementation submitted; results pending execution and review.**

## Hypothesis
Five independent local processes communicating over HTTP can recover every document after any two processes stop, and reject and repair a corrupt replica.

## Method
Run from the repository root with Python 3.10+:

    python -m lumen.network_experiment
    python -m unittest discover -s tests -v

Thirty synthetic objects; five loopback servers with independent directories; three copies per object. Exhaust all ten pairs of unavailable processes (300 retrievals). Stop and restart processes; detect a deliberately altered object and repair it using a verified copy. No external traffic or dependencies. The test harness provides a static roster, replication placement and repair; these are not autonomous peer discovery or replication.

## Acceptance criteria
300/300 correct recoveries, corrupt response rejected, intact copy recovered, repaired replica verified. Record application payload bytes, stored bytes, median retrieval latency and elapsed time. These bytes exclude protocol overhead, failed response bodies and health traffic; they are not total network usage. No power or carbon estimate is reported without measurements.

## Limitations
One physical host; HTTP without authentication, bound to loopback; no independent devices, NAT, discovery, network partition, Byzantine security or distributed consensus. Never expose the prototype to the public internet. No environmental superiority claim.

## Next: LUM-002B and LUM-003
Evaluate an existing peer protocol such as IPFS/libp2p rather than shipping this test transport. Validate on independent devices with explicit consent and quotas. Measure baseline and incremental wall power, CPU/memory, actual network traffic, durability, latency and availability. Compare an equivalently durable centralized baseline under matched workload. Publish raw measurements, hardware and uncertainty. Use null for missing energy/carbon. No volunteer deployment before a threat model and resource-control validation.
