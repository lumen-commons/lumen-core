"""LUM-014A: matched, bounded resident KV prefix reuse. Local synthetic data only."""
import argparse
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time
from lumen.token_benchmark import clean_env, local_server, parse_completion, request, save, sha256

MODES = ("cold", "native", "affinity")
SLOTS = 2
CONTEXT = 2048
# Distinct prefixes; repeated requests differ only in their final question.
TOPICS = {
    "A": ("ARCHIVE RECORD", "Preserve the catalogue with verified checksums and redundant records."),
    "B": ("GARDEN REGISTER", "Water the seedlings at dawn and record soil moisture and plant height."),
    "C": ("WORKSHOP MANUAL", "Inspect tools before use and record measurements and maintenance dates."),
}
ORDER = "ABACBCABACBC"

def workload():
    counts = dict.fromkeys(TOPICS, 0)
    rows = []
    for group in ORDER:
        counts[group] += 1
        title, fact = TOPICS[group]
        doc = title + "\n" + "\n".join(f"Section {i}: {fact}" for i in range(1, 13))
        prompt = doc + f"\nQuestion {counts[group]}: What does section {counts[group]} say?\nAnswer:"
        rows.append((group + str(counts[group]), group, prompt))
    return rows

class Affinity:
    """Online exact document identity, LRU eviction. No future workload knowledge."""
    def __init__(self):
        self.keys = {}
        self.last = {}
        self.clock = 0

    def choose(self, group):
        self.clock += 1
        if group in self.keys:
            slot = self.keys[group]
        else:
            free = set(range(SLOTS)) - set(self.keys.values())
            if free:
                slot = min(free)
            else:
                victim = min(self.keys, key=self.last.__getitem__)
                slot = self.keys.pop(victim)
                del self.last[victim]
            self.keys[group] = slot
        self.last[group] = self.clock
        return slot

def server_args(server, model, port, threads):
    return [str(server), "-m", str(model), "--host", "127.0.0.1",
            "--port", str(port), "-t", str(threads), "-tb", str(threads),
            "-ngl", "0", "-c", str(CONTEXT), "-np", str(SLOTS),
            "--spec-type", "none", "--cache-ram", "0",
            "--no-cache-idle-slots"]

def resource_sample(proc):
    """Server process CPU seconds and current working set; no energy proxy."""
    try:
        if os.name == "nt":
            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            h = kernel.OpenProcess(0x0400 | 0x0010, False, proc.pid)
            if not h:
                return None
            try:
                times = [wintypes.FILETIME() for _ in range(4)]
                mem = Counters()
                mem.cb = ctypes.sizeof(mem)
                if not kernel.GetProcessTimes(h, *[ctypes.byref(t) for t in times]):
                    return None
                if not psapi.GetProcessMemoryInfo(h, ctypes.byref(mem), mem.cb):
                    return None
                cpu = sum((t.dwHighDateTime << 32) + t.dwLowDateTime for t in times[2:]) / 1e7
                return {"cpu_seconds": cpu, "rss_bytes": mem.WorkingSetSize}
            finally:
                kernel.CloseHandle(h)
        if platform.system() == "Linux":
            fields = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()
            return {"cpu_seconds": (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK"),
                    "rss_bytes": int(fields[21]) * os.sysconf("SC_PAGE_SIZE")}
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    return None

def metric(timings, name):
    v = timings.get(name)
    if type(v) is not int or v < 0:
        raise ValueError("Missing or invalid timing counter: " + name)
    return v

def completion(port, prompt, mode, slot, tokens):
    start = time.perf_counter()
    response = request(port, "completion", {
        "prompt": prompt, "n_predict": tokens, "temperature": 0, "seed": 42,
        "cache_prompt": mode != "cold", "id_slot": slot, "return_tokens": True,
        "stream": False, "ignore_eos": False})
    elapsed = time.perf_counter() - start
    row = parse_completion(response)
    row["wall_seconds"] = elapsed
    # In pinned upstream server-common.cpp these are n_prompt_processed and n_prompt_cached.
    # tokens_cached is NOT used as a count of avoided computations.
    row["prompt_processed"] = metric(response["timings"], "prompt_n")
    row["prompt_reused"] = metric(response["timings"], "cache_n")
    row["requested_slot"] = slot
    row["returned_slot"] = response.get("id_slot")
    return row

def summarize(rows, phases, ids):
    by = {(r["round"], r["mode"], r["id"]): r for r in rows}
    if len(rows) != len(by) or len(by) != 3 * len(MODES) * len(ids):
        raise ValueError("Incomplete or duplicate trials")
    def same(a,b):
        return all(a[k] == b[k] for k in ("tokens","content","stop_type"))
    stable = all(same(by[0,"cold",i], by[r,"cold",i]) for r in range(3) for i in ids)
    cold_valid = all(r["prompt_reused"] == 0 for r in rows if r["mode"] == "cold")
    result = {}
    for mode in MODES:
        rounds = []
        for r in range(3):
            base = [by[r,"cold",i] for i in ids]
            native = [by[r,"native",i] for i in ids]
            test = [by[r,mode,i] for i in ids]
            wall = sum(x["wall_seconds"] for x in test)
            total = sum(x["prompt_processed"] for x in test)
            rounds.append({"round": r, "wall_seconds": wall,
                "speedup_vs_cold": sum(x["wall_seconds"] for x in base)/wall,
                "speedup_vs_native": sum(x["wall_seconds"] for x in native)/wall,
                "prompt_processed": total, "prompt_reused": sum(x["prompt_reused"] for x in test),
                "prompt_ms": sum(x["prompt_ms"] for x in test),
                "decode_ms": sum(x["decode_ms"] for x in test),
                "exact": sum(same(a,b) for a,b in zip(base,test)),
                "native_processed": sum(x["prompt_processed"] for x in native),
                "cold_processed": sum(x["prompt_processed"] for x in base)})
        equal = all(x["exact"] == len(ids) for x in rounds)
        gate = stable and cold_valid and equal and mode != "cold" and all(
            x["speedup_vs_cold"] >= 1.05 and x["prompt_processed"] < x["cold_processed"] for x in rounds)
        own = gate and mode == "affinity" and all(x["speedup_vs_native"] >= 1.05
                 and x["prompt_processed"] < x["native_processed"] for x in rounds)
        p = [x for x in phases if x["mode"] == mode]
        cpu = [x.get("cpu_seconds") for x in p]
        rss = [x.get("max_sampled_rss_bytes") for x in p]
        result[mode] = {"rounds": rounds, "exact_all": equal,
            "median_speedup_vs_cold": statistics.median(x["speedup_vs_cold"] for x in rounds),
            "median_speedup_vs_native": statistics.median(x["speedup_vs_native"] for x in rounds),
            "native_or_reuse_gate": gate, "affinity_incremental_gate": own,
            "server_cpu_seconds": sum(cpu) if len(cpu)==3 and all(v is not None for v in cpu) else None,
            "max_sampled_rss_bytes": max(rss) if len(rss)==3 and all(v is not None for v in rss) else None}
    return {"cold_repeatable": stable, "cold_no_reuse": cold_valid, "modes": result,
            "energy_measured": False, "task_quality_established": False}

def run(a):
    server, model = (Path(p).resolve(strict=True) for p in (a.server,a.target))
    if not server.is_file() or not model.is_file():
        raise ValueError("Expected local files")
    def cli(flag):
        p = subprocess.run([str(server),flag], capture_output=True, text=True,
                           errors="replace", timeout=60, check=True, env=clean_env())
        return (p.stdout+p.stderr).strip()
    help_text = cli("--help")
    if any(f not in help_text for f in ("--cache-ram","--no-cache-idle-slots","--spec-type")):
        raise RuntimeError("Unsupported runtime")
    out = Path(a.out).resolve()
    if out.exists():
        raise FileExistsError("Choose new output")
    out.parent.mkdir(parents=True, exist_ok=True)
    logs = out.with_suffix(".logs")
    logs.mkdir(exist_ok=False)
    tasks = workload()
    args = server_args(server, model, a.port, a.threads)
    report = {"experiment":"LUM-014A", "status":"RUNNING", "runtime":cli("--version"),
        "binary_sha256":sha256(server), "target_sha256":sha256(model),
        "platform":platform.platform(), "threads":a.threads, "logical_cpus":os.cpu_count(),
        "slots":SLOTS,"total_context":CONTEXT,"max_output_tokens":a.tokens,
        "cache_ram_mib":0,"server_flags":args[3:], "workload":tasks, "rows":[], "phases":[],
        "energy_j":None}
    save(out,report)
    try:
        for i in range(3):
            for mode in MODES[i:]+MODES[:i]:
                phase = {"round":i,"mode":mode,"status":"RUNNING"}
                report["phases"].append(phase)
                save(out,report)
                affinity = Affinity()
                with local_server(args,a.port,logs/f"{i}-{mode}.log") as proc:
                    # Identical short warmup, never shares document prefix.
                    completion(a.port,"Warmup: one two three","cold",0,8)
                    start = resource_sample(proc)
                    samples = [start]
                    for ident,group,prompt in (tasks if i%2==0 else reversed(tasks)):
                        slot = affinity.choose(group) if mode=="affinity" else -1
                        row = completion(a.port,prompt,mode,slot,a.tokens)
                        samples.append(resource_sample(proc))
                        report["rows"].append({"round":i,"mode":mode,"id":ident,"group":group,**row})
                        save(out,report)
                    end = samples[-1]
                    phase["cpu_seconds"] = end["cpu_seconds"]-start["cpu_seconds"] if start and end else None
                    phase["max_sampled_rss_bytes"] = max(s["rss_bytes"] for s in samples) if all(samples) else None
                phase["status"] = "COMPLETE"
                save(out,report)
        report["summary"] = summarize(report["rows"],report["phases"],[x[0] for x in tasks])
        report["status"] = "COMPLETE"
    except (Exception,KeyboardInterrupt) as exc:
        report["status"]="FAILED"
        report["error_type"]=type(exc).__name__
        save(out,report)
        raise
    save(out,report)
    import json
    print(json.dumps(report["summary"],indent=2))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server",required=True)
    p.add_argument("--target",required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--tokens",type=int,default=24)
    p.add_argument("--port",type=int,default=18731)
    p.add_argument("--out",default="lum-014a.json")
    a=p.parse_args()
    if not (1<=a.threads<=(os.cpu_count() or 1) and 8<=a.tokens<=64 and 1024<=a.port<=65535):
        p.error("Outside pilot bounds")
    run(a)

if __name__=="__main__":
    main()
