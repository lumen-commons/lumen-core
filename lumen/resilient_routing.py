"""LUM-006B: bounded parallel exact retrieval with an on-demand circuit breaker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import statistics
import tempfile
import time
from urllib.request import Request, build_opener, ProxyHandler

from lumen.federated_semantic import (DOCUMENTS, QUERIES, EXPECTED, DIM,
    canonical, digest, exact, layout, prepare, real_encoder, score, start_peer,
    stop_peer, valid_vector, verify, write_json, MAX_BODY)


@dataclass
class Peer:
    port: int
    open_until: float = 0.0
    failed: bool = False
    ewma: float | None = None

    def timeout(self):
        return .5 if self.ewma is None else min(.5,max(.1,4*self.ewma+.025))


def fetch(peer, port, q, k, timeout):
    request = Request(f"http://127.0.0.1:{port}/search",
                      data=canonical({"vector":q,"k":k}),
                      headers={"Content-Type":"application/json"})
    # Never use a system proxy for local peer traffic.
    with build_opener(ProxyHandler({})).open(request,timeout=timeout) as response:
        body=response.read(MAX_BODY+1)
    if len(body)>MAX_BODY:
        raise ValueError("Oversized response")
    return json.loads(body)["entries"]


class Router:
    """Single coordinator, serialized queries; state is local and in memory."""
    def __init__(self, ports, manifest, dim, cooldown=2.0, transport=fetch,
                 clock=time.monotonic):
        self.peers=[Peer(p) for p in ports]
        self.manifest=manifest
        self.dim=dim
        self.cooldown=cooldown
        self.transport=transport
        self.clock=clock
        self.inventory=[{key for key,row in manifest.items() if i in row["peers"]}
                        for i in range(len(ports))]

    def update_endpoint(self,i,port):
        # A trusted discovery mechanism supplies the new endpoint. No reset of breaker.
        self.peers[i].port=port
        self.peers[i].ewma=None

    def coverage(self, peers):
        return set().union(*(self.inventory[i] for i in peers))

    def select(self, candidates, covered):
        # Exhaustive set cover is appropriate only for this three-peer pilot.
        target=covered | self.coverage(candidates)
        for size in range(len(candidates)+1):
            options=[group for group in combinations(candidates,size)
                     if covered | self.coverage(group)==target]
            if options:
                return list(min(options,key=lambda group:(
                    sum(self.peers[i].ewma if self.peers[i].ewma is not None else .05
                        for i in group),group)))
        return []

    def search(self,q,k=3):
        if not valid_vector(q,self.dim) or type(k) is not int or not 1<=k<=100:
            raise ValueError("Invalid query")
        now=self.clock()
        due=[i for i,p in enumerate(self.peers) if p.failed and now>=p.open_until]
        closed=[i for i,p in enumerate(self.peers) if not p.failed]
        attempted,answered,failed,recovered=[],[],[],[]
        rejected=0
        found={}
        timeouts={}
        def request(i):
            p=self.peers[i]
            t=time.perf_counter()
            try:
                rows=self.transport(i,p.port,q,k,timeouts[i])
                if not isinstance(rows,list) or len(rows)!=min(k,len(self.inventory[i])):
                    return i,None,time.perf_counter()-t,1
                if any(not verify(r,i,self.manifest,self.dim) for r in rows):
                    return i,None,time.perf_counter()-t,1
                if len({r["record"]["id"] for r in rows})!=len(rows):
                    return i,None,time.perf_counter()-t,1
                return i,rows,time.perf_counter()-t,0
            except (OSError,ValueError,TypeError,KeyError,OverflowError):
                return i,None,time.perf_counter()-t,0

        def wave(indices):
            nonlocal rejected
            if not indices:
                return
            attempted.extend(indices)
            for i in indices:
                timeouts[i]=self.peers[i].timeout()
            with ThreadPoolExecutor(max_workers=len(indices)) as pool:
                results=list(pool.map(request,indices))
            for i,rows,elapsed,bad in results:
                p=self.peers[i]
                rejected+=bad
                if rows is None:
                    failed.append(i)
                    p.failed=True
                    p.open_until=self.clock()+self.cooldown
                    continue
                if p.failed:
                    recovered.append(i)
                p.failed=False
                p.open_until=0
                p.ewma=elapsed if p.ewma is None else .2*elapsed+.8*p.ewma
                answered.append(i)
                for r in rows:
                    found[r["record"]["id"]]=r

        # Due recovery probes travel as real search requests, not idle background traffic.
        wave(sorted(set(due+self.select(closed,self.coverage(due)))))
        # If a selected peer fails, request remaining eligible replicas as needed.
        remaining=[i for i in closed if i not in attempted]
        while remaining:
            next_wave=self.select(remaining,self.coverage(answered))
            if not next_wave:
                break
            wave(next_wave)
            remaining=[i for i in remaining if i not in attempted]
        covered=self.coverage(answered)
        unavailable=[i for i,p in enumerate(self.peers) if p.failed]
        ranks=exact(list(found.values()),q,k)
        return {"results":[{"record":r["record"],"score":score(q,r["vector"]),
                            "record_sha256":digest(r["record"])} for r in ranks],
                "responding_peers":sorted(answered),"attempted_peers":attempted,
                "failed_this_query":failed,"recovered_peers":recovered,
                "unavailable_peers":unavailable,
                "not_contacted_peers":[i for i in range(len(self.peers)) if i not in attempted],
                "inventory_covered":len(covered),"inventory_total":len(self.manifest),
                "degraded":bool(unavailable or rejected or len(covered)<len(self.manifest)),
                "rejected_responses":rejected,"socket_timeouts_seconds":timeouts,
                "coverage_is_inventory_claim_not_proof_of_complete_results":True}


def experiment(root,encode,identity,dim,docs=DOCUMENTS,queries=QUERIES,
               expected=EXPECTED,cooldown=2.0):
    entries,cache=prepare(root,docs,encode,identity,dim)
    paths,manifest=layout(root,entries,dim,identity)
    vectors=encode(queries)
    if len(vectors)!=len(queries) or not all(valid_vector(v,dim) for v in vectors):
        raise ValueError("Invalid query embeddings")
    processes,ports=[],[]
    scenarios={}
    with tempfile.TemporaryDirectory() as td:
        try:
            for i,path in enumerate(paths):
                p,port=start_peer(path,Path(td)/f"ready-{i}.json")
                processes.append(p); ports.append(port)
            router=Router(ports,manifest,dim,cooldown)
            def row(j):
                q=vectors[j]
                reference=[r["record"]["id"] for r in exact(entries,q,3)]
                t=time.perf_counter()
                result=router.search(q)
                elapsed=(time.perf_counter()-t)*1000
                ids=[r["record"]["id"] for r in result["results"]]
                return {"query":queries[j],"search_ms":elapsed,
                        "matches_exact":ids==reference,"reference_ids":reference,
                        "expected_top1":bool(ids and ids[0]==expected[j]),**result}
            # Warm every query, then stop a peer known to have answered the last query.
            scenarios["all_online"]=[row(j) for j in range(len(queries))]
            victim=scenarios["all_online"][-1]["responding_peers"][0]
            stop_peer(processes[victim])
            # Force first detection by probing that same peer if selection changes:
            # use the observed selection, then explicitly report whether failure was detected.
            scenarios["first_failure"]=[row(0)]
            # If coverage selection avoided victim, a direct health probe is needed.
            if not router.peers[victim].failed:
                # Select no artificial fault notification; force a real search by marking
                # the other healthy peer's EWMA high enough to prefer the victim.
                for i,p in enumerate(router.peers):
                    if i!=victim: p.ewma=.5
                router.peers[victim].ewma=.001
                scenarios["first_failure"].append(row(0))
            scenarios["one_offline_warm"]=[row(j) for j in range(len(queries))]
            # Discovery is explicit, recovery is automatic on the next due query.
            processes[victim],port=start_peer(paths[victim],Path(td)/f"ready-{victim}.json")
            router.update_endpoint(victim,port)
            delay=max(0,router.peers[victim].open_until-time.monotonic())
            time.sleep(delay+.03)
            scenarios["restarted"]=[row(j) for j in range(len(queries))]
            # Stop the two peers that actually served the last request.
            lost=scenarios["restarted"][-1]["responding_peers"][:2]
            for i in lost:
                stop_peer(processes[i])
            scenarios["two_offline_detection"]=[row(0)]
            scenarios["two_offline_warm"]=[row(j) for j in range(len(queries))]
        finally:
            for p in processes:
                stop_peer(p)
    full_names=("all_online","first_failure","one_offline_warm","restarted")
    full_ok=all(r["matches_exact"] and r["inventory_covered"]==len(docs) and not r["rejected_responses"]
                for name in full_names for r in scenarios[name])
    warm_ok=all(victim in r["unavailable_peers"] and victim not in r["attempted_peers"]
                for r in scenarios["one_offline_warm"])
    recovery_ok=any(victim in r["recovered_peers"] for r in scenarios["restarted"])
    partial_ok=all(r["degraded"] and r["inventory_covered"]<len(docs)
                   for r in scenarios["two_offline_warm"])
    medians={name:statistics.median(r["search_ms"] for r in rows)
             for name,rows in scenarios.items()}
    return {"experiment":"LUM-006B","scope":"three_loopback_processes_one_host",
            "encoder":identity,"documents":len(docs),"queries":len(queries),
            "cache":cache,"stopped_peer":victim,"two_stopped_peers":lost,
            "median_search_ms":medians,"gates":{"exact_with_one_loss":full_ok,
                "breaker_skips_failed_peer":warm_ok,"automatic_recovery":recovery_ok,
                "partial_coverage_disclosed":partial_ok,
                "warm_failure_median_below_100ms":medians["one_offline_warm"]<100},
            "scenarios":scenarios,"physical_network_validated":False,"energy_wh":None}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".lumen-resilient"))
    p.add_argument("--out",type=Path,default=Path("lum-006b.json"))
    a=p.parse_args()
    encode,identity=real_encoder()
    report=experiment(a.root,encode,identity,DIM)
    write_json(a.out,report)
    print("REPORT:",a.out.resolve())
