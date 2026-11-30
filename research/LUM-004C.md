# LUM-004C — Persistent Federated Semantic Search

Status: prototype submitted. Local fixture and real model runs must be reported separately.

Five original historical summaries from the LUM-004A corpus (copied as a standalone fixture while PR #6 is open). Encoder: same pinned MiniLM revision evaluated in LUM-004B. Documents are encoded only when their record hash or encoder identity changes. Cache entries are checked for corruption, normalized vectors and matching key. Writes use atomic replacement; single writer only. Query vectors are not cached.

Three separate HTTP peer processes listen on ephemeral loopback ports. Each persistent exact index contains two-of-three placement for each document, not three physical hosts. Coordinator queries all peers, deduplicates results, verifies record/vector SHA-256 against its trusted local publisher manifest, and recomputes cosine scores. Trusted manifest authenticity is assumed; hashes do not prove historical truth or protect against an attacker controlling the publisher/cache. A malicious peer can omit or withhold results; inventory coverage is not a completeness proof. No public listener, authentication protocol, public participation, remote deployment, or real network/energy claim.

Gate: initial cache miss followed by zero document re-encoding on replay; exact global top-k matches with all peers, one peer stopped, and that peer restarted from its existing index; two-peer loss disclosed with reduced inventory coverage. Fixture tests use deterministic one-hot vectors and test only mechanics, not semantic quality. Real-model demo uses five hand-authored queries; report top-1 against expected IDs descriptively, not as independent evaluation.

Run:
    python -m unittest discover -s tests -p test_federated_semantic.py -v
    python -m pip install --only-binary=:all: -r requirements-federation.txt
    python -m lumen.federated_semantic --out lum-004c.json

Run a second time with the same root to verify cross-invocation cache reuse. The model still loads for query encoding. Keep exact local ranking on tiny shards; E-means remains an experimental large-index option based on LUM-004B (not implemented in this pilot). Do not expose loopback demo to public traffic. Next gate: larger permissioned corpus, independent physical hosts, authenticated manifest distribution, consent, load, and network metrics.
