"""LUM-004B: public relevance judgments and matched vector-index retrieval."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import time
import urllib.request
import zipfile

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
MD5 = "5f7d1de60b170fc8027bb7898e2efca1"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_data(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        if hashlib.md5(tmp.read_bytes()).hexdigest() != MD5:
            raise ValueError("Dataset checksum mismatch")
        tmp.replace(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
        raise ValueError("Dataset checksum mismatch")
    with zipfile.ZipFile(path) as z:
        def records(name):
            with z.open("scifact/" + name) as f:
                return [json.loads(line) for line in f]
        corpus = records("corpus.jsonl")
        queries = {str(r["_id"]): r["text"] for r in records("queries.jsonl")}
        qrels = {}
        with z.open("scifact/qrels/test.tsv") as f:
            for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"), delimiter="\t"):
                qrels.setdefault(r["query-id"], {})[r["corpus-id"]] = int(r["score"])
    ids = [str(r["_id"]) for r in corpus]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate corpus identifiers")
    if any(not set(rel).issubset(ids) for rel in qrels.values()):
        raise ValueError("Missing judged document")
    keys = sorted(qrels)
    docs = [(r.get("title","") + ". " + r["text"]).strip() for r in corpus]
    return ids, docs, keys, [queries[k] for k in keys], qrels


def relevance(ranks, keys, ids, qrels):
    import math
    ndcg, recall = [], []
    for row, key in zip(ranks, keys):
        rel = qrels[key]
        positive = {k for k, v in rel.items() if v > 0}
        gains = [max(0, rel.get(ids[i], 0)) if i >= 0 else 0 for i in row]
        dcg = sum((2**g-1)/math.log2(j+2) for j,g in enumerate(gains))
        ideal = sum((2**g-1)/math.log2(j+2) for j,g in enumerate(sorted(rel.values(), reverse=True)[:10]))
        ndcg.append(dcg/ideal if ideal else 0.0)
        recall.append(len({ids[i] for i in row if i >= 0} & positive)/len(positive) if positive else 0.0)
    return {"ndcg_at_10": statistics.mean(ndcg), "relevance_recall_at_10": statistics.mean(recall)}


def run(args):
    import numpy as np
    import faiss
    import sklearn
    import torch
    import sentence_transformers
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import HfApi
    from faiss.contrib.e_means import NumpyEmeans
    faiss.omp_set_num_threads(1)
    torch.set_num_threads(1)
    ids, docs, keys, queries, qrels = load_data(args.dataset)
    revision = HfApi().model_info(MODEL, revision=args.revision).sha
    model = SentenceTransformer(MODEL, revision=revision, device="cpu", trust_remote_code=False)
    t = time.perf_counter()
    x = np.ascontiguousarray(model.encode(docs, batch_size=16, normalize_embeddings=True, show_progress_bar=True), dtype=np.float32)
    encode_docs = time.perf_counter()-t
    t = time.perf_counter()
    q = np.ascontiguousarray(model.encode(queries, batch_size=16, normalize_embeddings=True, show_progress_bar=True), dtype=np.float32)
    encode_queries = time.perf_counter()-t
    if not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("Nonfinite embeddings")
    d = x.shape[1]
    result = {}
    def bench(search):
        search(q[:1])
        timings, ranks = [], []
        for _ in range(3):
            rows, elapsed = [], []
            for v in q:
                t = time.perf_counter_ns()
                row = search(v.reshape(1,-1))[0]
                elapsed.append((time.perf_counter_ns()-t)/1e6)
                rows.append(row)
            timings.extend(elapsed)
            if not ranks:
                ranks = rows
        return np.asarray(ranks), {"median_query_ms": statistics.median(timings),
                                   "p95_query_ms": float(np.percentile(timings,95))}
    t = time.perf_counter()
    exact = faiss.IndexFlatL2(d)
    exact.add(x)
    build = time.perf_counter()-t
    exact_ranks, metrics = bench(lambda v: exact.search(v,10)[1])
    result["dense_exact"] = {**metrics, **relevance(exact_ranks,keys,ids,qrels),
                             "build_seconds": build, "exact_top10_recall": 1.0}
    t = time.perf_counter()
    lexical = TfidfVectorizer(ngram_range=(1,2), min_df=1, dtype=np.float32)
    doc_terms = lexical.fit_transform(docs)
    lex_build = time.perf_counter()-t
    q_terms = lexical.transform(queries)
    lex_ranks, lex_ms = [], []
    for v in q_terms:
        t = time.perf_counter_ns()
        scores = (doc_terms @ v.T).toarray().ravel()
        lex_ranks.append(np.argsort(-scores, kind="stable")[:10])
        lex_ms.append((time.perf_counter_ns()-t)/1e6)
    result["tfidf"] = {**relevance(lex_ranks,keys,ids,qrels),
        "build_seconds":lex_build,"median_query_ms":statistics.median(lex_ms),
        "p95_query_ms":float(np.percentile(lex_ms,95))}
    for method in ("kmeans", "emeans"):
        for seed in (42,43,44):
            t = time.perf_counter()
            if method == "kmeans":
                km = faiss.Kmeans(d,64,niter=25,nredo=1,seed=seed)
                km.train(x)
                centers = km.centroids
            else:
                em = NumpyEmeans(d,64,nepochs=5,seed=seed)
                centers,_ = em.train(x)
            train_seconds = time.perf_counter()-t
            centers = np.ascontiguousarray(centers,dtype=np.float32)
            t = time.perf_counter()
            quantizer = faiss.IndexFlatL2(d)
            quantizer.add(centers)
            idx = faiss.IndexIVFFlat(quantizer,d,64,faiss.METRIC_L2)
            idx.is_trained = True
            idx.add(x)
            build_seconds = time.perf_counter()-t
            for probes in (1,4,8,16,32):
                idx.nprobe = probes
                ranks, latency = bench(lambda v: idx.search(v,10)[1])
                agreement = statistics.mean(len(set(a) & {i for i in b if i>=0})/10 for a,b in zip(exact_ranks,ranks))
                key = f"{method}_seed{seed}_nprobe{probes}"
                result[key] = {**latency, **relevance(ranks,keys,ids,qrels),
                    "exact_top10_recall":agreement,"train_seconds":train_seconds,
                    "build_seconds":build_seconds,"seed":seed,"nprobe":probes,
                    "passes_quality_gate": agreement >= .95 and
                    relevance(ranks,keys,ids,qrels)["ndcg_at_10"] >= result["dense_exact"]["ndcg_at_10"]-.01,
                    "passes_index_latency_gate": latency["median_query_ms"] < result["dense_exact"]["median_query_ms"] and
                    latency["p95_query_ms"] < result["dense_exact"]["p95_query_ms"]}
    return {"experiment":"LUM-004B","scope":"local_retrieval_only",
        "dataset":"BEIR SciFact test","dataset_md5":MD5,"model":MODEL,
        "model_revision":revision,"documents":len(ids),"queries":len(keys),
        "dimensions":d,"threads":1,"clusters":64,
        "document_encoding_seconds":encode_docs,"query_encoding_seconds":encode_queries,
        "versions":{"faiss":faiss.__version__,"numpy":np.__version__,"torch":torch.__version__,
                    "sklearn":sklearn.__version__,"sentence_transformers":sentence_transformers.__version__},
        "energy_wh":None,"results":result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path("data/scifact.zip"))
    p.add_argument("--revision",default="main")
    p.add_argument("--out",type=Path,default=Path("lum-004b.json"))
    a=p.parse_args()
    report=run(a)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("REPORT:",a.out.resolve())
