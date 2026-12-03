"""LUM-012A: matched Windows host resource measurements, not electrical energy."""
import argparse
import ctypes
import datetime
import hashlib
import json
import random
import statistics
import threading
import time
from pathlib import Path
from lumen import workload_benchmark as w

INTERVAL = 0.25
SEED = 1201


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    def seconds(self):
        return ((self.high << 32) + self.low) / 10_000_000


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                ("total_phys", ctypes.c_uint64), ("avail_phys", ctypes.c_uint64),
                ("total_page", ctypes.c_uint64), ("avail_page", ctypes.c_uint64),
                ("total_virtual", ctypes.c_uint64), ("avail_virtual", ctypes.c_uint64),
                ("avail_extended", ctypes.c_uint64)]


def windows_provider():
    """Host-wide counters. Kernel time includes idle; subtract idle once."""
    if not hasattr(ctypes, "WinDLL"):
        raise RuntimeError("Live resource benchmark requires Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    get_times = kernel.GetSystemTimes
    get_times.argtypes = [ctypes.POINTER(FileTime)] * 3
    get_times.restype = ctypes.c_int
    get_memory = kernel.GlobalMemoryStatusEx
    get_memory.argtypes = [ctypes.POINTER(MemoryStatus)]
    get_memory.restype = ctypes.c_int

    def snapshot():
        idle, kernel_time, user = FileTime(), FileTime(), FileTime()
        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        if not get_times(ctypes.byref(idle), ctypes.byref(kernel_time), ctypes.byref(user)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not get_memory(ctypes.byref(memory)):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"monotonic_s": time.perf_counter(),
                "idle_cpu_s": idle.seconds(),
                "total_cpu_s": kernel_time.seconds() + user.seconds(),
                "total_phys_bytes": int(memory.total_phys),
                "available_phys_bytes": int(memory.avail_phys)}
    return snapshot


def measure(samples):
    if len(samples) < 2:
        raise ValueError("At least two samples required")
    first, last = samples[0], samples[-1]
    elapsed = last["monotonic_s"] - first["monotonic_s"]
    total = last["total_cpu_s"] - first["total_cpu_s"]
    idle = last["idle_cpu_s"] - first["idle_cpu_s"]
    if elapsed <= 0 or total <= 0 or idle < -1e-6 or idle > total + 1e-6:
        raise ValueError("Invalid host counter deltas")
    busy = max(0.0, total-idle)
    available = [s["available_phys_bytes"] for s in samples]
    totals = {s["total_phys_bytes"] for s in samples}
    if len(totals) != 1 or any(a < 0 or a > first["total_phys_bytes"] for a in available):
        raise ValueError("Invalid physical RAM samples")
    gaps = [b["monotonic_s"]-a["monotonic_s"] for a,b in zip(samples,samples[1:])]
    if any(g <= 0 for g in gaps):
        raise ValueError("Nonmonotonic samples")
    return {"sample_count":len(samples),"elapsed_s":elapsed,
            "host_busy_cpu_seconds":busy,"host_total_cpu_seconds":total,
            "host_cpu_utilization_pct":100*busy/total,
            "host_busy_cpu_seconds_per_wall_second":busy/elapsed,
            "total_physical_ram_bytes":first["total_phys_bytes"],
            "minimum_available_ram_bytes":min(available),
            "median_available_ram_bytes":statistics.median(available),
            "peak_sampled_used_ram_bytes":first["total_phys_bytes"]-min(available),
            "initial_available_ram_bytes":available[0],
            "final_available_ram_bytes":available[-1],
            "max_sample_gap_s":max(gaps)}


def observe(action, provider, interval=INTERVAL):
    stop = threading.Event()
    samples, errors = [], []
    def sample_loop():
        while not stop.wait(interval):
            try:
                samples.append(provider())
            except Exception as exc:
                errors.append(str(exc))
                return
    start_utc = utc()
    samples.append(provider())
    worker = threading.Thread(target=sample_loop, daemon=True)
    worker.start()
    try:
        result = action()
    finally:
        stop.set()
        worker.join()
        samples.append(provider())
    end_utc = utc()
    if errors:
        raise RuntimeError("Resource sampling failed: "+str(errors))
    return result, {"start_utc":start_utc,"end_utc":end_utc,
                    "metrics":measure(samples),"samples":samples}


def compare_idle(work, idle, correct, requests):
    a,b = work["metrics"], idle["metrics"]
    # Negative estimate is retained: host activity varies and attribution is approximate.
    adjusted = a["host_busy_cpu_seconds"] - a["elapsed_s"]*b["host_busy_cpu_seconds_per_wall_second"]
    return {"idle_adjusted_host_cpu_seconds_estimate":adjusted,
            "host_busy_cpu_seconds_per_request":a["host_busy_cpu_seconds"]/requests if requests else None,
            "host_busy_cpu_seconds_per_correct":a["host_busy_cpu_seconds"]/correct if correct else None,
            "idle_adjusted_cpu_seconds_per_request_estimate":adjusted/requests if requests else None,
            "idle_adjusted_cpu_seconds_per_correct_estimate":adjusted/correct if correct else None,
            "energy_joules":None,"joules_per_request":None,"joules_per_correct":None}


def benchmark(out, provider, idle_seconds=20, rounds=2):
    if rounds not in (1,2) or not 5 <= idle_seconds <= 120:
        raise ValueError("Invalid rounds or idle interval")
    rows = w.corpus()
    random.Random(w.SEED).shuffle(rows)
    order = list(w.POLICIES)
    random.Random(SEED).shuffle(order)
    report = {"experiment":"LUM-012A","status":"INCOMPLETE","created_utc":utc(),
              "rounds":rounds,"idle_seconds":idle_seconds,"sample_interval_s":INTERVAL,
              "corpus_sha256":hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
              "options":w.h.b.OPTIONS,"runs":[],"errors":[],"energy_joules":None,
              "limitations":["Host-wide CPU and sampled physical RAM, including unrelated processes",
                             "Idle adjustment estimates background CPU activity; not electrical power or process attribution",
                             "Sampled RAM peak is a lower bound on observed host usage, not model peak",
                             "Same synthetic LUM-011 corpus for matched resource comparison, not independent quality validation",
                             "No physical meter attached; joules and watts unavailable",
                             "Monitoring introduces overhead; OS cache, thermal state and background work uncontrolled"]}
    try:
        report["ollama_version"] = w.h.b.get_json("/api/version")
        if report["ollama_version"]["version"] != "0.40.19":
            raise ValueError("Wrong Ollama version")
        report["model"] = w.h.b.model_info(w.d.MODEL)
        if report["model"]["digest"] != w.h.q.MODELS[w.d.MODEL]:
            raise ValueError("Wrong model digest")
        for rnd in range(rounds):
            for policy in (order if rnd==0 else list(reversed(order))):
                print(f"Round {rnd+1}/{rounds}: {policy}; idle baseline",flush=True)
                w.h.reset_models()
                _, idle = observe(lambda: time.sleep(idle_seconds), provider)
                print("Measuring workload",flush=True)
                result, work = observe(lambda: w.run(policy,rows),provider)
                summary = w.summarize(result,rows)
                report["runs"].append({"round":rnd,"policy":policy,"summary":summary,
                                       "idle":idle,"work":work,"result":result,
                                       "resource_summary":compare_idle(work,idle,summary["correct"],summary["completed"])})
                w.h.save(out,report)
                if result["errors"] or summary["completed"] != len(rows):
                    raise RuntimeError("Incomplete workload: "+policy)
        if w.h.b.model_info(w.d.MODEL)["digest"] != w.h.q.MODELS[w.d.MODEL]:
            raise ValueError("Model changed")
        report["status"]="COMPLETE"
    except Exception as exc:
        report["errors"].append(str(exc))
    w.h.save(out,report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("lum-012a.json"))
    parser.add_argument("--rounds",type=int,choices=(1,2),default=2)
    parser.add_argument("--idle-seconds",type=int,default=20,choices=range(5,121),metavar="5..120")
    args = parser.parse_args()
    report = benchmark(args.out,windows_provider(),args.idle_seconds,args.rounds)
    print(json.dumps({"status":report["status"],"runs":[{"round":r["round"],"policy":r["policy"],
               "quality":r["summary"],"work":r["work"]["metrics"],"idle":r["idle"]["metrics"],
               **r["resource_summary"]} for r in report["runs"]],"errors":report["errors"]},indent=2))
    return 0 if report["status"]=="COMPLETE" else 1


if __name__=="__main__":
    raise SystemExit(main())
