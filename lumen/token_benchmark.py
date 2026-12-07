"""LUM-013A: paired greedy decoding benchmark with local llama-server.

No downloads, no public listener, no energy inference. One server at a time.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import time
from urllib.request import Request, build_opener, ProxyHandler

PROMPTS = [
    ("copy_en", "Copy the following passage exactly, starting after Answer:\n"
     "The archive preserves records. The library preserves books. "
     "The archive preserves records. The library preserves books.\nAnswer:"),
    ("copy_pt", "Copia exatamente este texto:\nA biblioteca guarda livros. "
     "O arquivo guarda documentos. A biblioteca guarda livros. "
     "O arquivo guarda documentos.\nResposta:"),
    ("code", "Complete the Python code without explanation:\n"
     "def square(x):\n    return x*x\n\ndef cube(x):\n    return x*x*x\n"
     "\ndef fourth_power(x):\n"),
    ("structured", "Continue this JSON array with eight more distinct objects "
     "using the same keys: [{\"id\":1,\"active\":true},{\"id\":2,\"active\":true},"),
    ("reason_en", "Question: Why can two computers be slower than one when "
     "running a language model? Give a concise explanation.\nAnswer:"),
    ("reason_pt", "Pergunta: Como distinguir potência elétrica de energia "
     "consumida? Explica com um exemplo simples.\nResposta:"),
    ("summary", "Summarize in two sentences: An archive stores three copies "
     "of each record. If two devices fail, a third may retain the record. "
     "Keeping copies costs storage and electricity. The archive verifies "
     "integrity before returning a record.\nSummary:"),
    ("creative", "Continue this short story in English: At dawn the engineer "
     "opened the old laptop and discovered a message from the future."),
]
MODES = {"baseline": "none", "ngram": "ngram-simple",
         "ngram_map": "ngram-map-k", "draft": "draft-simple"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def request(port, endpoint, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(f"http://127.0.0.1:{port}/{endpoint}", data=data,
                  headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=timeout) as response:
        body = response.read(8 * 1024 * 1024 + 1)
    if len(body) > 8 * 1024 * 1024:
        raise ValueError("Oversized response")
    return json.loads(body)


def command(server, target, draft, mode, port, threads, context, k, lookup=12, hits=1):
    args = [str(server), "-m", str(target), "--host", "127.0.0.1",
            "--port", str(port), "-t", str(threads), "-tb", str(threads),
            "-c", str(context), "-ngl", "0", "-np", "1",
            "--spec-type", MODES[mode]]
    if mode in ("ngram", "ngram_map"):
        prefix = "--spec-" + MODES[mode]
        args += [prefix+"-size-n", str(lookup), prefix+"-size-m", str(k),
                 prefix+"-min-hits", str(hits)]
    if mode == "draft":
        args += ["--spec-draft-n-max", str(k)]
        if draft is None:
            raise ValueError("Draft GGUF required")
        args += ["--spec-draft-model", str(draft), "--spec-draft-ngl", "0",
                 "--spec-draft-threads", str(threads),
                 "--spec-draft-threads-batch", str(threads)]
    return args


def clean_env():
    # Ignore ambient llama-server overrides and proxy configuration.
    return {k:v for k,v in os.environ.items() if not k.upper().startswith("LLAMA_ARG_")}


@contextmanager
def local_server(args, port, logfile):
    # Caller supplies a trusted local binary. Fail before launch if port is occupied.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    with logfile.open("wb") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                env=clean_env())
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited: {logfile}")
                try:
                    if request(port, "health", timeout=1).get("status") == "ok":
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(.25)
            else:
                raise TimeoutError(f"Server startup timeout: {logfile}")
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def parse_completion(response):
    ids, content, timings = (response.get(k) for k in ("tokens","content","timings"))
    if (not isinstance(ids,list) or not ids or any(type(t) is not int or t<0 for t in ids)
            or not isinstance(content,str) or not isinstance(timings,dict)
            or response.get("truncated") is not False
            or response.get("stop_type") not in ("eos","limit","word")):
        raise ValueError("Invalid, empty, unfinished or truncated completion")
    def metric(name):
        x=timings.get(name)
        if x is None:
            return None
        if type(x) not in (int,float) or not math.isfinite(x) or x<0:
            raise ValueError("Invalid timing: "+name)
        return x
    n, accepted = metric("draft_n"), metric("draft_n_accepted")
    if n is not None and accepted is not None and accepted>n:
        raise ValueError("Invalid draft counts")
    return {"tokens":ids,"content":content,"stop_type":response["stop_type"],
            "output_tokens":len(ids),"prompt_ms":metric("prompt_ms"),
            "decode_ms":metric("predicted_ms"),"decode_tokens_s":metric("predicted_per_second"),
            "draft_n":n,"draft_n_accepted":accepted,
            "acceptance":accepted/n if n and accepted is not None else None,
            "tokens_cached":response.get("tokens_cached")}


def completion(port, prompt, max_tokens):
    # Raw completion isolates the decoder, not chat instruction quality.
    start=time.perf_counter()
    response=request(port,"completion",{"prompt":prompt,"n_predict":max_tokens,
        "temperature":0,"seed":42,"cache_prompt":False,"return_tokens":True,
        "stream":False,"ignore_eos":False})
    result=parse_completion(response)
    result["wall_seconds"]=time.perf_counter()-start
    return result


def summarize(rows, modes, rounds, prompts):
    by={(r["round"],r["mode"],r["prompt_id"]):r for r in rows}
    expected=rounds*len(modes)*len(prompts)
    if len(rows)!=expected or len(by)!=expected:
        raise ValueError("Incomplete or duplicate trials")
    def same(a,b):
        return all(a[k]==b[k] for k in ("tokens","content","stop_type"))
    baseline_stable=all(same(by[(0,"baseline",p)],by[(i,"baseline",p)])
                        for i in range(rounds) for p in prompts)
    results={}
    for mode in modes:
        paired=[]
        for i in range(rounds):
            base=[by[(i,"baseline",p)] for p in prompts]
            test=[by[(i,mode,p)] for p in prompts]
            total=sum(r["wall_seconds"] for r in test)
            baseline=sum(r["wall_seconds"] for r in base)
            if total<=0 or baseline<=0:
                raise ValueError("Invalid elapsed")
            paired.append({"round":i,"exact_matches":sum(same(a,b) for a,b in zip(base,test)),
                           "wall_seconds":total,"baseline_seconds":baseline,
                           "speedup":baseline/total,
                           "output_tokens":sum(r["output_tokens"] for r in test),
                           "draft_tokens":sum(r["draft_n"] or 0 for r in test),
                           "draft_counts_complete":all(r["draft_n"] is not None for r in test)})
        equal=all(r["exact_matches"]==len(prompts) for r in paired)
        evidence=any(r["draft_tokens"]>0 for r in paired)
        complete=all(r["draft_counts_complete"] for r in paired)
        results[mode]={"rounds":paired,"exact_output_all":equal,
                       "median_speedup":statistics.median(r["speedup"] for r in paired),
                       "speculation_observed":evidence if mode!="baseline" else None,
                       "draft_counts_complete":complete,
                       "exact_speed_gate":bool(mode!="baseline" and baseline_stable and equal
                           and all(r["speedup"]>=1.05 for r in paired)),
                       "pilot_speed_gate":bool(mode!="baseline" and baseline_stable and equal
                           and evidence and complete and all(r["speedup"]>=1.05 for r in paired))}
    return {"baseline_repeatable":baseline_stable,"modes":results,
            "energy_measured":False,"general_quality_equivalence_established":False}


def save(path, report):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",
                   encoding="utf-8")
    tmp.replace(path)


def run(a):
    server,target=(Path(p).resolve(strict=True) for p in (a.server,a.target))
    draft=Path(a.draft).resolve(strict=True) if a.draft else None
    if not all(p.is_file() for p in (server,target) + ((draft,) if draft else ())):
        raise ValueError("Expected local files")
    if draft and sha256(draft)==sha256(target):
        raise ValueError("Draft must differ from target")
    help_text=subprocess.run([str(server),"--help"],capture_output=True,text=True,
                            errors="replace",env=clean_env(),timeout=60,check=True)
    help_text=help_text.stdout+help_text.stderr
    modes=["baseline","ngram"]+(["ngram_map"] if a.compare_map else [])+(["draft"] if draft else [])
    flags=["--spec-type","ngram-simple"]
    for mode in ("ngram","ngram_map"):
        if mode in modes:
            flags += ["--spec-"+MODES[mode]+suffix for suffix in ("-size-n","-size-m","-min-hits")]
    if a.compare_map:
        flags+=["ngram-map-k"]
    if draft:
        flags+=["draft-simple","--spec-draft-n-max","--spec-draft-model","--spec-draft-ngl",
                "--spec-draft-threads","--spec-draft-threads-batch"]
    if any(f not in help_text for f in flags):
        raise RuntimeError("Unsupported llama-server build; inspect --help")
    version=subprocess.run([str(server),"--version"],capture_output=True,text=True,
                           errors="replace",env=clean_env(),timeout=60,check=True)
    out=Path(a.out).resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        raise FileExistsError("Choose a new report filename")
    logs=out.with_suffix(".logs")
    logs.mkdir(exist_ok=False)
    report={"experiment":"LUM-013B","status":"RUNNING","runtime":(version.stdout+version.stderr).strip(),
            "binary_sha256":sha256(server),"target_sha256":sha256(target),
            "draft_sha256":sha256(draft) if draft else None,
            "platform":platform.platform(),"logical_cpus":os.cpu_count(),
            "threads":a.threads,"context":a.context,"max_tokens":a.tokens,
            "draft_max":a.k,"ngram_lookup":a.lookup,"ngram_min_hits":a.hits,
            "modes":modes,"prompts":PROMPTS,"temperature":0,"seed":42,
            "round_count":len(modes),"cache_prompt":False,"rows":[],"phases":[],
            "energy_j":None}
    save(out,report)
    try:
        # Latin square balances phase positions. Reverse prompt order on odd rounds.
        for i in range(len(modes)):
            order=modes[i:]+modes[:i]
            for mode in order:
                log=logs/f"{i}-{mode}.log"
                args=command(server,target,draft,mode,a.port,a.threads,a.context,a.k,a.lookup,a.hits)
                phase={"round":i,"mode":mode,"status":"RUNNING","start_utc":time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"log":log.name}
                report["phases"].append(phase)
                save(out,report)
                start=time.perf_counter()
                with local_server(args,a.port,log):
                    completion(a.port,"Complete this phrase: one two three",8)
                    phase["startup_and_warmup_seconds"]=time.perf_counter()-start
                    for prompt_id,prompt in (PROMPTS if i%2==0 else reversed(PROMPTS)):
                        row=completion(a.port,prompt,a.tokens)
                        report["rows"].append({"round":i,"mode":mode,"prompt_id":prompt_id,**row})
                        save(out,report)
                phase["elapsed_seconds_including_load_and_shutdown"]=time.perf_counter()-start
                phase["end_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
                phase["status"]="COMPLETE"
                save(out,report)
        report["summary"]=summarize(report["rows"],modes,len(modes),[p[0] for p in PROMPTS])
        report["status"]="COMPLETE"
    except (Exception, KeyboardInterrupt) as exc:
        report["status"]="FAILED"
        report["error_type"]=type(exc).__name__
        save(out,report)
        raise
    save(out,report)
    print(json.dumps(report["summary"],indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server",required=True)
    p.add_argument("--target",required=True)
    p.add_argument("--draft")
    p.add_argument("--compare-map",action="store_true")
    p.add_argument("--lookup",type=int,default=12)
    p.add_argument("--hits",type=int,default=1)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--context",type=int,default=1024)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--k",type=int,default=4)
    p.add_argument("--port",type=int,default=18731)
    p.add_argument("--out",default="lum-013b.json")
    a=p.parse_args()
    if not (1<=a.threads<=(os.cpu_count() or 1) and 512<=a.context<=8192
            and 8<=a.tokens<=256 and 1<=a.k<=16 and 1<=a.lookup<=64
            and 1<=a.hits<=16 and 1024<=a.port<=65535):
        p.error("Outside pilot bounds")
    run(a)


if __name__=="__main__":
    main()
