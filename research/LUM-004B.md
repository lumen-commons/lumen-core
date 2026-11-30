# LUM-004B — Semantic Knowledge Engine

Status: prototype submitted; full benchmark not yet executed.

Question: does dense semantic retrieval improve judged relevance over lexical TF-IDF, and can the official E-means trainer support an approximate FAISS inverted index with lower retrieval cost without materially degrading quality?

Use BEIR SciFact official test judgments and corpus, downloaded at runtime from the BEIR dataset host (published checksum checked; MD5 is an integrity check, not an authenticity guarantee). Source: https://github.com/beir-cellar/beir/wiki/Datasets-available . No corpus or model weights committed or redistributed. Model: sentence-transformers/all-MiniLM-L6-v2, Apache-2.0, downloaded from Hugging Face with remote code disabled; resolved revision recorded. Review upstream dataset terms before redistribution. Documents and claims stay local after downloads; no inference API.

Run with Python 3.14 on CPU:
    python -m pip install --only-binary=:all: -r requirements-semantic.txt
    python -m lumen.semantic_experiment --out lum-004b.json

Compare TF-IDF, exact normalized dense L2 retrieval, FAISS IVFFlat with Lloyd K-means vs official NumpyEmeans centroids. Same vectors, 64 centroids, seeds 42/43/44, fixed nprobe grid (1/4/8/16/32). L2 on normalized vectors has the same document ordering as cosine. No test-label training or tuning; report all grid outcomes, not a chosen winner. The model may have seen related datasets during pretraining; not a clean model-training holdout. This is a local benchmark, not distributed retrieval or factual verification. Abstracts can be truncated by the model.

Metrics: nDCG@10, judged recall@10, recall of exact dense top ten, median and P95 per-query index time (embedding cost separately), centroid training and index build times. Repeated dense query timing; lexical timing only once, lexical feature transformation excluded. Compare latency between dense indices, not end-to-end lexical vs dense timing. Report raw results; no significance claim. Predeclared pilot gate: for each seed at the same nprobe, exact-top10 recall >=95%, nDCG@10 no more than 0.01 absolute below exact, and lower median and P95 index time than exact. E-means should also beat Lloyd training cost at comparable quality; no production adoption without larger independent tests and amortization analysis. No energy claims. No changes to routing selection.

LUM-006A local evidence: LARE retained as routing reference. E-means reduced cost evaluations but did not satisfy CPU gate. Routing and knowledge research remain separate.
