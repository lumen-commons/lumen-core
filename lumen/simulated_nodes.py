"""LUM-014C: independent Python HTTP nodes; no LLM, simulated compute only."""
import argparse
from contextlib import contextmanager, ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import multiprocessing as mp
from pathlib import Path
import re
import statistics
import time
from lumen.distributed_cache_benchmark import Router, MODES, workload, correct
from lumen.token_benchmark import request, save

MAX_BODY=32768
# Illustrative constants, not calibrated hardware measurements.
PREFILL_MS=10.0
DECODE_MS=50.0
NETWORK_MS=2.0

class SimCache:
    def __init__(self):
        self.prefix=[]
    def reset(self):
        n=len(self.prefix)
        self.prefix=[]
        return n
    def complete(self,prompt):
        if not isinstance(prompt,str) or len(prompt)>16000:
            raise ValueError("Invalid prompt")
        # Extract the requested identifier from the supplied document, never expected labels.
        q=re.search(r"Question: What is the reference number in section (\d+)\?\nAnswer:$",prompt)
        if not q:
            raise ValueError("Unsupported synthetic query")
        matches=re.findall(r"^Section "+re.escape(q[1])+r": the assigned reference number is (\d+)\.",prompt,re.M)
        if len(matches)!=1:
            raise ValueError("Missing or ambiguous section")
        units=prompt.split()
        reused=0
        for a,b in zip(self.prefix,units):
            if a!=b:
                break
            reused+=1
        # Always process at least the last unit.
        reused=min(reused,len(units)-1)
        processed=len(units)-reused
        self.prefix=units
        return {"content":matches[0],"units_processed":processed,"units_reused":reused,
                "modeled_ms":processed*PREFILL_MS+DECODE_MS+NETWORK_MS}

def worker(ready):
    cache=SimCache()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def reply(self,status,data):
            body=json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.path=="/health":
                self.reply(200,{"status":"ok"})
            else:
                self.reply(404,{"error":"unknown path"})
        def do_POST(self):
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=MAX_BODY:
                    raise ValueError("Invalid body length")
                payload=json.loads(self.rfile.read(n))
                if not isinstance(payload,dict):
                    raise ValueError("Expected object")
                if self.path=="/reset":
                    result={"erased":cache.reset()}
                elif self.path=="/complete":
                    result=cache.complete(payload.get("prompt"))
                else:
                    self.reply(404,{"error":"unknown path"})
                    return
            except (ValueError,TypeError):
                self.reply(400,{"error":"invalid synthetic request"})
                return
            self.reply(200,result)
    with HTTPServer(("127.0.0.1",0),Handler) as server:
        ready.send(server.server_port)
        ready.close()
        server.serve_forever()

@contextmanager
def node():
    ctx=mp.get_context("spawn")
    reader,writer=ctx.Pipe(duplex=False)
    proc=ctx.Process(target=worker,args=(writer,))
    try:
        proc.start()
        writer.close()
        if not reader.poll(20):
            raise TimeoutError("Node startup timeout")
        port=reader.recv()
        if request(port,"health",timeout=5).get("status")!="ok":
            raise RuntimeError("Node unhealthy")
        yield port,proc.pid
    finally:
        reader.close()
        writer.close()
        if proc.pid is not None:
            if proc.is_alive():
                proc.terminate()
            proc.join(5)
            if proc.is_alive():
                proc.kill()
                proc.join()

def summarize(rows,ids):
    by={(r["round"],r["mode"],r["id"]):r for r in rows}
    if len(rows)!=4*len(ids) or len(by)!=len(rows):
        raise ValueError("Incomplete or duplicate trials")
    rounds=[]
    for i in range(2):
        data={}
        for mode in MODES:
            subset=[by[i,mode,k] for k in ids]
            data[mode]={"correct":sum(r["correct"] for r in subset),
                "units_processed":sum(r["units_processed"] for r in subset),
                "units_reused":sum(r["units_reused"] for r in subset),
                "modeled_ms":sum(r["modeled_ms"] for r in subset),
                "http_wall_ms":sum(r["http_wall_ms"] for r in subset),
                "node_requests":[sum(r["node"]==n for r in subset) for n in range(2)]}
        a,b=(data[m] for m in MODES)
        rounds.append({"round":i,**data,"modeled_speedup":a["modeled_ms"]/b["modeled_ms"]})
    return {"rounds":rounds,"all_correct":all(r[m]["correct"]==len(ids) for r in rounds for m in MODES),
            "median_modeled_speedup":statistics.median(r["modeled_speedup"] for r in rounds),
            "less_modeled_work_every_round":all(r["cache_aware"]["units_processed"]<r["round_robin"]["units_processed"] for r in rounds),
            "real_inference_tested":False,"physical_network_tested":False,"energy_measured":False}

def run(out):
    out=Path(out).resolve()
    if out.exists():
        raise FileExistsError("Choose new output filename")
    out.parent.mkdir(parents=True,exist_ok=True)
    tasks=workload()
    report={"experiment":"LUM-014C","status":"RUNNING","topology":"single-host-python-simulation",
            "model_loaded":False,"units":"whitespace-separated strings, not LLM tokens",
            "cost_assumptions_ms":{"per_processed_unit":PREFILL_MS,"decode_per_request":DECODE_MS,
            "network_per_request":NETWORK_MS},"rows":[],"tasks":tasks}
    save(out,report)
    try:
        with ExitStack() as stack:
            endpoints=[stack.enter_context(node()) for _ in range(2)]
            ports=[p for p,_ in endpoints]
            report["nodes"]=[{"port":p,"pid":pid} for p,pid in endpoints]
            if len(set(ports))!=2 or len({pid for _,pid in endpoints})!=2:
                raise RuntimeError("Nodes not independent")
            for i in range(2):
                for mode in (MODES if i==0 else MODES[::-1]):
                    for p in ports:
                        request(p,"reset",{},timeout=5)
                    router=Router(mode)
                    used=set()
                    for task in (tasks if i==0 else reversed(tasks)):
                        n=router.choose(task["group"])
                        start=time.perf_counter()
                        row=request(ports[n],"complete",{"prompt":task["prompt"]},timeout=5)
                        elapsed=(time.perf_counter()-start)*1000
                        if n not in used and row["units_reused"]!=0:
                            raise RuntimeError("Cache reset failed")
                        used.add(n)
                        router.record(n,task["group"])
                        report["rows"].append({"round":i,"mode":mode,"id":task["id"],"node":n,
                            "group":task["group"],"correct":correct(row["content"],task["expected"]),
                            "http_wall_ms":elapsed,**row})
                        save(out,report)
        report["summary"]=summarize(report["rows"],[t["id"] for t in tasks])
        report["status"]="COMPLETE"
    except (Exception,KeyboardInterrupt) as exc:
        report["status"]="FAILED"
        report["error_type"]=type(exc).__name__
        save(out,report)
        raise
    save(out,report)
    print(json.dumps(report["summary"],indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="lum-014c.json")
    run(p.parse_args().out)

if __name__=="__main__":
    mp.freeze_support()
    main()
