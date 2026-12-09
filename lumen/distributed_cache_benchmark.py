"""LUM-014B: two private, resident inference endpoints; sequential routing pilot."""
import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path
from lumen.token_benchmark import clean_env, local_server, parse_completion, request, save, sha256
from lumen.reuse_benchmark import metric
import subprocess

PORTS=(18731,18732)
MODEL_SHA="183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4"
MODES=("round_robin","cache_aware")
# New fictional records, different values per section. No personal data.
RECORDS={
    "archive": (17,42,63,29,81,35,94,56),
    "garden": (28,71,46,93,15,62,38,54),
    "workshop": (84,31,57,19,66,23,48,75),
}

def workload():
    groups=list(RECORDS)*4
    random.Random(1402).shuffle(groups)
    seen=dict.fromkeys(RECORDS,0)
    tasks=[]
    for group in groups:
        seen[group]+=1
        i=seen[group]
        doc="Register "+group+"\n"+"\n".join(
            f"Section {j}: the assigned reference number is {value}. "
            "The number is an identifier, not a quantity. Copy it exactly."
            for j,value in enumerate(RECORDS[group],1))
        prompt=(doc+"\nReturn only the reference number requested.\n"
                f"Question: What is the reference number in section {i}?\nAnswer:")
        tasks.append({"id":f"{group}-{i}","group":group,"prompt":prompt,
                      "expected":str(RECORDS[group][i-1])})
    return tasks

def correct(text,expected):
    return re.fullmatch(re.escape(expected)+r"[.]?",text.strip()) is not None

class Router:
    def __init__(self,mode):
        if mode not in MODES:
            raise ValueError("Invalid mode")
        self.mode=mode
        self.resident=[None,None]
        self.next=0
    def choose(self,group):
        if self.mode=="cache_aware" and group in self.resident:
            return self.resident.index(group)
        i=self.next
        self.next=1-i
        return i
    def record(self,node,group):
        self.resident[node]=group

def args_for(server,model,port):
    return [str(server),"-m",str(model),"--host","127.0.0.1","--port",str(port),
            "-t","2","-tb","2","-c","1024","-np","1","-ngl","0",
            "--spec-type","none","--cache-ram","0","--no-cache-idle-slots","--slots"]

def serve(a):
    s,m=(Path(p).resolve(strict=True) for p in (a.server,a.target))
    if not s.is_file() or not m.is_file() or sha256(m)!=MODEL_SHA:
        raise ValueError("Expected the pinned Qwen 1.5B GGUF from LUM-014A")
    log=Path(a.log).resolve()
    if log.exists():
        raise FileExistsError("Choose a fresh node log")
    v=subprocess.run([str(s),"--version"],capture_output=True,text=True,
                     errors="replace",env=clean_env(),check=True,timeout=60)
    if "d9fdc03b8" not in v.stdout+v.stderr:
        raise ValueError("Expected pinned build 13044")
    print(json.dumps({"runtime":(v.stdout+v.stderr).strip(),"binary_sha256":sha256(s),
        "model_sha256":MODEL_SHA,"port":a.port,"threads":2,"context":1024},indent=2),flush=True)
    with local_server(args_for(s,m,a.port),a.port,log) as proc:
        print("Private node ready; Ctrl+C stops it.",flush=True)
        while proc.poll() is None:
            time.sleep(.5)
        raise RuntimeError("Node exited")

def erase(port):
    result=request(port,"slots/0?action=erase",{},timeout=20)
    n=result.get("n_erased")
    if result.get("id_slot")!=0 or type(n) is not int or n<0:
        raise ValueError("Unverified slot reset")
    return n

def infer(port,prompt):
    start=time.perf_counter()
    r=request(port,"completion",{"prompt":prompt,"n_predict":8,
        "temperature":0,"seed":42,"cache_prompt":True,"id_slot":0,
        "return_tokens":True,"stream":False,"ignore_eos":False,"stop":["\n"]},timeout=180)
    wall=time.perf_counter()-start
    row=parse_completion(r)
    if r.get("id_slot")!=0:
        raise ValueError("Unexpected slot")
    row.update(wall_seconds=wall,prompt_processed=metric(r["timings"],"prompt_n"),
               prompt_reused=metric(r["timings"],"cache_n"))
    return row

def preflight():
    for port in PORTS:
        if request(port,"health",timeout=10).get("status")!="ok":
            raise ValueError("Endpoint not healthy")
        slots=request(port,"slots",timeout=10)
        if not isinstance(slots,list) or len(slots)!=1 or slots[0].get("id")!=0:
            raise ValueError("Expected one dedicated slot per endpoint")
        erase(port)
    # Detect accidental tunnel aliasing. Not proof of physical host identity.
    infer(PORTS[0],"Return the number 7. Answer:")
    if erase(PORTS[1])!=0:
        raise ValueError("Endpoints may alias or be in use")
    if erase(PORTS[0])<=0:
        raise ValueError("Endpoint isolation not established")
    for port in PORTS:
        infer(port,"Return the number 8. Answer:")
        erase(port)

def summarize(rows,tasks):
    by={(r["round"],r["mode"],r["id"]):r for r in rows}
    ids=[t["id"] for t in tasks]
    if len(rows)!=4*len(ids) or len(by)!=len(rows):
        raise ValueError("Incomplete or duplicate trials")
    def same(a,b):
        return all(a[k]==b[k] for k in ("tokens","content","stop_type"))
    rounds=[]
    for i in range(2):
        a=[by[i,"round_robin",k] for k in ids]
        b=[by[i,"cache_aware",k] for k in ids]
        def totals(x):
            return {"wall_seconds":sum(r["wall_seconds"] for r in x),
                "prompt_processed":sum(r["prompt_processed"] for r in x),
                "prompt_reused":sum(r["prompt_reused"] for r in x),
                "correct":sum(r["correct"] for r in x),
                "hits":sum(r["prompt_reused"]>0 for r in x),
                "node_requests":[sum(r["node"]==n for r in x) for n in range(2)]}
        base,test=totals(a),totals(b)
        if min(base["wall_seconds"],test["wall_seconds"])<=0:
            raise ValueError("Invalid duration")
        rounds.append({"round":i,"round_robin":base,"cache_aware":test,
            "exact_matches":sum(same(x,y) for x,y in zip(a,b)),
            "speedup":base["wall_seconds"]/test["wall_seconds"],
            "quality_noninferior_per_item":all(not x["correct"] or y["correct"] for x,y in zip(a,b))})
    # Predeclared strict rubric: 100% in both policies, not merely identical output.
    quality=all(r["round_robin"]["correct"]==r["cache_aware"]["correct"]==len(ids) for r in rounds)
    return {"rounds":rounds,"quality_gate":quality,
        "median_speedup":statistics.median(r["speedup"] for r in rounds),
        "pilot_gate":quality and all(r["speedup"]>=1.05 and
            r["cache_aware"]["prompt_processed"]<r["round_robin"]["prompt_processed"] for r in rounds),
        "physical_host_identity_verified":False,"energy_measured":False,
        "concurrent_load_tested":False}

def run(a):
    out=Path(a.out).resolve()
    if out.exists():
        raise FileExistsError("Choose a new report")
    tasks=workload()
    report={"experiment":"LUM-014B","status":"RUNNING","topology":a.topology,
        "model_sha256_expected":MODEL_SHA,"model_identity_attestation":"operator",
        "ports":PORTS,"threads_per_node":2,"context_per_node":1024,
        "tasks":tasks,"rows":[],"resets":[]}
    save(out,report)
    try:
        preflight()
        for i in range(2):
            for mode in (MODES if i==0 else MODES[::-1]):
                report["resets"].append({"round":i,"mode":mode,
                    "erased":[erase(p) for p in PORTS]})
                router=Router(mode)
                used=set()
                for task in (tasks if i==0 else reversed(tasks)):
                    n=router.choose(task["group"])
                    row=infer(PORTS[n],task["prompt"])
                    if n not in used and row["prompt_reused"]!=0:
                        raise ValueError("Unexpected reuse after phase reset")
                    used.add(n)
                    router.record(n,task["group"])
                    report["rows"].append({"round":i,"mode":mode,"node":n,"id":task["id"],
                        "group":task["group"],"correct":correct(row["content"],task["expected"]),**row})
                    save(out,report)
        report["summary"]=summarize(report["rows"],tasks)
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
    sp=p.add_subparsers(dest="action",required=True)
    s=sp.add_parser("serve")
    s.add_argument("--server",required=True)
    s.add_argument("--target",required=True)
    s.add_argument("--port",type=int,choices=PORTS,default=18731)
    s.add_argument("--log",required=True)
    r=sp.add_parser("run")
    r.add_argument("--topology",required=True,choices=["operator-declared-physical","single-host"])
    r.add_argument("--out",default="lum-014b.json")
    r.add_argument("--dedicated-nodes",action="store_true",required=True,
                   help="Authorize clearing both dedicated test caches; no other clients")
    a=p.parse_args()
    (serve if a.action=="serve" else run)(a)

if __name__=="__main__":
    main()
