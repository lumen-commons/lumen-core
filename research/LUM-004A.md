# LUM-004A — The Shared Mind: federated retrieval

Status: implementation submitted; CI pending.

Five original short summaries of historical public-domain documents, with source URLs from the US National Archives, dates and rights metadata. This is a deliberately narrow English-language pilot, not a representative global collection or full archival copies. Each record resides on two of three loopback HTTP peers. The client queries each peer, verifies each returned record against a trusted SHA-256 manifest, removes duplicates and ranks results using deterministic lexical token overlap. No paid API or external service is contacted during execution.

Run: `python -m lumen.knowledge_search`.

Acceptance: five predefined questions rank their expected record first, both with all peers and with one peer stopped; outage is disclosed; an unrelated query returns no results; a simulated manifest mismatch is rejected. This is a small hand-selected smoke test, not independent retrieval accuracy validation. The harness knows the corpus and placement; the retrieval function only uses peer endpoints and hashes. Hashes verify agreement with the trusted manifest, not historical truth or source authenticity. Peers are loopback-only; no public service.

Next: broaden the licensed corpus across languages and disciplines; establish independent held-out relevance judgments, compare lexical and semantic embeddings, implement a verifiable manifest distribution protocol, then evaluate local-model answers with citations and abstention. No generation or semantic model exists yet. Do not infer environmental benefits.
