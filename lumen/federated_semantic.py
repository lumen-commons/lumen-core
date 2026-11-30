"""LUM-004C: persistent embeddings and exact federation over loopback."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen

from lumen.federation_corpus import DOCUMENTS

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIM = 384
MAX_BODY = 2_000_000
QUERIES = [
    "Which document announced separation from Britain?",
    "What protects freedom of religion and speech?",
    "Which document established the three branches of government?",
    "Which proclamation freed enslaved people in designated rebel areas?",
    "Which amendment abolished slavery?",
]
EXPECTED = ["declaration-1776", "bill-of-rights-1791", "constitution-1787",
            "emancipation-1863", "amendment-13-1865"]


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(canonical(obj))
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def valid_vector(v, dim):
    return (isinstance(v, list) and len(v) == dim and
            all(type(x) in (float, int) and math.isfinite(x) for x in v) and
            abs(math.sqrt(sum(x*x for x in v))-1) < 1e-4)


def prepare(root, docs, encode, identity, dim):
    entries, hits, misses = [], 0, []
    for doc in docs:
        key = digest({"encoder": identity, "record": doc})
        path = root / "cache" / (key+".json")
        try:
            value = read_json(path)
            if value["key"] != key or digest(value["vector"]) != value["sha256"] or not valid_vector(value["vector"], dim):
                raise ValueError("Invalid cached embedding")
            entries.append({"record":doc,"vector":value["vector"]})
            hits += 1
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            entries.append(None)
            misses.append((len(entries)-1, doc, key, path))
    if misses:
        vectors = encode([d["title"]+". "+d["text"] for _,d,_,_ in misses])
        if len(vectors) != len(misses):
            raise ValueError("Encoder returned wrong count")
        for (i,doc,key,path),v in zip(misses,vectors):
            if not valid_vector(v,dim):
                raise ValueError("Invalid encoder vector")
            write_json(path, {"key":key,"vector":v,"sha256":digest(v)})
            entries[i] = {"record":doc,"vector":v}
    return entries, {"cache_hits":hits,"documents_encoded":len(misses)}


def score(q,v):
    return math.fsum(a*b for a,b in zip(q,v))


def exact(entries,q,k):
    return sorted(entries,key=lambda r:(-score(q,r["vector"]),r["record"]["id"]))[:k]


def layout(root, entries, dim, identity):
    shards = [[],[],[]]
    manifest = {}
    for i,entry in enumerate(entries):
        doc_id = entry["record"]["id"]
        if doc_id in manifest:
            raise ValueError("Duplicate document ID")
        peers = [i%3,(i+1)%3]
        manifest[doc_id] = {"record_sha256":digest(entry["record"]),
                            "vector_sha256":digest(entry["vector"]),"peers":peers}
        for p in peers:
            shards[p].append(entry)
    paths = []
    for i,shard in enumerate(shards):
        path = root / "peers" / str(i) / "index.json"
        value = {"encoder":identity,"dim":dim,"entries":shard}
        try:
            unchanged = read_json(path)==value
        except (OSError,ValueError):
            unchanged = False
        if not unchanged:
            write_json(path,value)
        paths.append(path)
    write_json(root/"manifest.json",{"encoder":identity,"dim":dim,"documents":manifest})
    return paths,manifest


def serve(index_path, ready):
    data = read_json(index_path)
    dim, entries = data["dim"], data["entries"]
    if not all(valid_vector(e["vector"],dim) for e in entries):
        raise ValueError("Corrupt index vector")
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def do_POST(self):
            try:
                n=int(self.headers.get("Content-Length","0"))
                if self.path!="/search" or not 0<n<=MAX_BODY:
                    raise ValueError("Invalid request")
                req=json.loads(self.rfile.read(n))
                q,k=req["vector"],req["k"]
                if not valid_vector(q,dim) or type(k) is not int or not 1<=k<=100:
                    raise ValueError("Invalid search")
                body=canonical({"entries":exact(entries,q,k)})
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ValueError,TypeError,KeyError,OverflowError):
                self.send_error(400)
    with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
        write_json(ready,{"port":server.server_address[1]})
        server.serve_forever()


def start_peer(index, ready):
    ready.unlink(missing_ok=True)
    p=subprocess.Popen([sys.executable,"-m","lumen.federated_semantic","--serve",
                        str(index),"--ready",str(ready)],
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            if p.poll() is not None:
                raise RuntimeError("Peer exited during startup")
            if ready.exists():
                return p,read_json(ready)["port"]
            time.sleep(.025)
        raise TimeoutError("Peer startup timed out")
    except BaseException:
        stop_peer(p)
        raise


def stop_peer(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def verify(entry, peer, manifest, dim):
    try:
        row=manifest[entry["record"]["id"]]
        return (peer in row["peers"] and
                digest(entry["record"])==row["record_sha256"] and
                valid_vector(entry["vector"],dim) and
                digest(entry["vector"])==row["vector_sha256"])
    except (KeyError,ValueError,TypeError,OverflowError):
        return False


def search(ports, manifest, q, k, dim):
    found, answered, unavailable, rejected = {}, [], [], 0
    payload=canonical({"vector":q,"k":k})
    for peer,port in enumerate(ports):
        if port is None:
            unavailable.append(peer)
            continue
        try:
            req=Request(f"http://127.0.0.1:{port}/search",data=payload,
                        headers={"Content-Type":"application/json"})
            with urlopen(req,timeout=2) as r:
                body=r.read(MAX_BODY+1)
            if len(body)>MAX_BODY:
                raise ValueError("Oversized response")
            rows=json.loads(body)["entries"]
            if not isinstance(rows,list) or len(rows)>k:
                raise ValueError("Invalid response")
            answered.append(peer)
            for entry in rows:
                if verify(entry,peer,manifest,dim):
                    found[entry["record"]["id"]]=entry
                else:
                    rejected+=1
        except (OSError,ValueError,KeyError,TypeError):
            unavailable.append(peer)
    covered=sum(any(p in answered for p in row["peers"]) for row in manifest.values())
    ranked=exact(list(found.values()),q,k)
    return {"results":[{"record":r["record"],"score":score(q,r["vector"]),
                        "record_sha256":digest(r["record"])} for r in ranked],
            "responding_peers":answered,"unavailable_peers":unavailable,
            "rejected_entries":rejected,"inventory_covered":covered,
            "inventory_total":len(manifest),
            "degraded":bool(unavailable or rejected),
            "coverage_is_inventory_claim_not_proof_of_complete_results":True}


def demo(root, docs, encode, identity, dim, queries, expected, k=3):
    root.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    entries,cold=prepare(root,docs,encode,identity,dim)
    cold["seconds"]=time.perf_counter()-t
    def forbidden(_):
        raise AssertionError("Cache replay attempted re-encoding")
    t=time.perf_counter()
    warm_entries,warm=prepare(root,docs,forbidden,identity,dim)
    warm["seconds"]=time.perf_counter()-t
    if entries!=warm_entries or warm["documents_encoded"]:
        raise AssertionError("Cache replay mismatch")
    paths,manifest=layout(root,entries,dim,identity)
    vectors=encode(queries)
    if len(vectors)!=len(queries) or not all(valid_vector(v,dim) for v in vectors):
        raise ValueError("Invalid query embeddings")
    processes,ports=[],[]
    with tempfile.TemporaryDirectory() as td:
        try:
            for i,path in enumerate(paths):
                p,port=start_peer(path,Path(td)/f"ready-{i}.json")
                processes.append(p); ports.append(port)
            scenarios={}
            for name in ("all_online","one_offline","restarted","two_offline"):
                if name=="one_offline":
                    stop_peer(processes[0])
                elif name=="restarted":
                    processes[0],ports[0]=start_peer(paths[0],Path(td)/"ready-0.json")
                elif name=="two_offline":
                    stop_peer(processes[0]); stop_peer(processes[1])
                rows=[]
                for text,q,wanted in zip(queries,vectors,expected):
                    reference=[r["record"]["id"] for r in exact(entries,q,k)]
                    t=time.perf_counter()
                    answer=search(ports,manifest,q,k,dim)
                    ids=[r["record"]["id"] for r in answer["results"]]
                    rows.append({"query":text,"expected_id":wanted,"reference_ids":reference,
                                 "matches_exact":ids==reference,"expected_top1":(bool(ids and ids[0]==wanted) if wanted is not None else None),
                                 "search_ms":(time.perf_counter()-t)*1000,**answer})
                scenarios[name]=rows
        finally:
            for p in processes:
                stop_peer(p)
    full_ok=all(r["matches_exact"] and r["inventory_covered"]==len(docs) and not r["rejected_entries"]
                for name in ("all_online","one_offline","restarted") for r in scenarios[name])
    full_ok=full_ok and all(r["unavailable_peers"]==([0] if name=="one_offline" else [])
                            for name in ("all_online","one_offline","restarted") for r in scenarios[name])
    outage_ok=all(r["degraded"] and len(r["unavailable_peers"])==2 and r["inventory_covered"]<len(docs)
                  for r in scenarios["two_offline"])
    return {"experiment":"LUM-004C","scope":"three_loopback_processes_one_host",
            "encoder":identity,"documents":len(docs),"queries":len(queries),
            "initial_cache":cold,"cache_replay":warm,
            "all_full_coverage_scenarios_match_exact":full_ok,
            "two_peer_loss_disclosed":outage_ok,
            "scenarios":scenarios,"energy_wh":None,"physical_network_validated":False}


def real_encoder():
    import torch
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(1)
    model=SentenceTransformer(MODEL,revision=REVISION,device="cpu",trust_remote_code=False)
    identity={"model":MODEL,"revision":REVISION,"normalize":True,"text_format":"title-dot-text-v1",
              "sentence_transformers":sentence_transformers.__version__,"torch":torch.__version__}
    def encode(texts):
        return model.encode(texts,normalize_embeddings=True,show_progress_bar=False).tolist()
    return encode,identity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serve",type=Path)
    p.add_argument("--ready",type=Path)
    p.add_argument("--root",type=Path,default=Path(".lumen-federation"))
    p.add_argument("--out",type=Path,default=Path("lum-004c.json"))
    p.add_argument("--query", help="Search arbitrary English text in the same four scenarios")
    a=p.parse_args()
    if a.serve:
        serve(a.serve,a.ready)
        return
    encode,identity=real_encoder()
    queries,expected=([a.query],[None]) if a.query else (QUERIES,EXPECTED)
    report=demo(a.root,DOCUMENTS,encode,identity,DIM,queries,expected)
    write_json(a.out,report)
    print("REPORT:",a.out.resolve())
    if not report["all_full_coverage_scenarios_match_exact"] or not report["two_peer_loss_disclosed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
