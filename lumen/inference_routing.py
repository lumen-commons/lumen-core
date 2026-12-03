"""LUM-007B: seeded, trace-calibrated simulation; not live inference."""
import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

# Rounded medians / observed latencies from LUM-007A on Dec 3.
# Prefix hit only calibrated for the three short-answer tasks.
# All time values are milliseconds, rates are output tokens per second.
PROFILES = {
    "windows": {"cold": 331.9383, "warm": 56.7227, "short_rate": 48.1806316,
                "long_first": 243.4671, "long_rate": 30.9202},
    "ubuntu": {"cold": 112.02626, "warm": 20.653252, "short_rate": 85.94883577, 
               "long_first": 85.144675, "long_rate": 58.178735},
}
POLICIES = ("round_robin", "fastest_static", "least_queue", "queue_aware_no_cache", "adaptive")
SCENARIOS = {
    # Offered arrival spacing is exponential. Other parameters are synthetic.
    "locality_light": dict(interval=350, locality=.8, eviction=.05, network=(8, 8), jitter=.10),
    "locality_busy": dict(interval=80, locality=.8, eviction=.05, network=(8, 8), jitter=.10),
    "no_locality": dict(interval=350, locality=0, eviction=.05, network=(8, 8), jitter=.10),
    "cache_eviction": dict(interval=350, locality=.8, eviction=.8, network=(8, 8), jitter=.10),
    "remote_fast_node": dict(interval=350, locality=.8, eviction=.05, network=(8, 180), jitter=.10),
    "mixed_long": dict(interval=160, locality=.5, eviction=.2, network=(8, 60), jitter=.25, long_fraction=.6),
}


@dataclass(frozen=True)
class Request:
    arrival: float
    prefix: int
    tokens: int
    long: bool
    noise: tuple
    evict: tuple


def make_trace(seed, count, config):
    rng = random.Random(seed)
    trace = []
    arrival, prefix = 0., -1
    for _ in range(count):
        arrival += rng.expovariate(1 / config["interval"])
        if rng.random() >= config["locality"] or prefix < 0:
            prefix += 1
        long = rng.random() < config.get("long_fraction", .2)
        tokens = 54 if long else rng.choice([2, 3, 4])
        # Counterfactual randomness assigned before routing, indexed by node.
        noise = tuple(rng.uniform(1 - config["jitter"], 1 + config["jitter"]) for _ in range(2))
        evict = tuple(rng.random() < config["eviction"] for _ in range(2))
        trace.append(Request(arrival, prefix, tokens, long, noise, evict))
    return trace


def service_ms(profile, req, hit):
    if req.long:
        first, rate = profile["long_first"], profile["long_rate"]
    else:
        first, rate = profile["warm" if hit else "cold"], profile["short_rate"]
    # First text already includes first-token generation; approximate remainder.
    return first + max(0, req.tokens - 1) * 1000 / rate


def simulate(trace, config, policy):
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    profiles = list(PROFILES.values())
    network = config["network"]
    estimated_free = [0., 0.]
    actual_free = [0., 0.]
    last_prefix = [None, None]
    latencies, queues = [], []
    counts, hits = [0, 0], 0
    for k, req in enumerate(trace):
        def score(i, use_cache=True, use_queue=True):
            arrive = req.arrival + network[i] / 2
            queue = max(0., estimated_free[i] - arrive) if use_queue else 0.
            warm = use_cache and last_prefix[i] == req.prefix and not req.long
            return network[i] + queue + service_ms(profiles[i], req, warm)
        if policy == "round_robin":
            i = k % 2
        elif policy == "fastest_static":
            # Strong static baseline accounts for workload and network, not queue/cache.
            i = min(range(2), key=lambda j: score(j, False, False))
        elif policy == "least_queue":
            i = min(range(2), key=lambda j: (
                max(0., estimated_free[j] - req.arrival - network[j] / 2),
                score(j, False, False)))
        elif policy == "queue_aware_no_cache":
            i = min(range(2), key=lambda j: score(j, False, True))
        else:
            i = min(range(2), key=score)
        arrival = req.arrival + network[i] / 2
        predicted_hit = last_prefix[i] == req.prefix and not req.long
        # The router knows assigned prefix and predicted completion only.
        # Eviction and runtime jitter are hidden from all policies.
        actual_hit = predicted_hit and not req.evict[i]
        start = max(arrival, actual_free[i])
        finish = start + service_ms(profiles[i], req, actual_hit) * req.noise[i]
        actual_free[i] = finish
        estimated_free[i] = max(arrival, estimated_free[i]) + service_ms(
            profiles[i], req, predicted_hit if policy == "adaptive" else False)
        last_prefix[i] = None if req.long else req.prefix
        latencies.append(finish + network[i] / 2 - req.arrival)
        queues.append(start - arrival)
        counts[i] += 1
        hits += int(actual_hit)
    n = len(latencies)
    return {"requests": n, "mean_ms": statistics.mean(latencies),
            "median_ms": statistics.median(latencies),
            "p95_ms": sorted(latencies)[math.ceil(.95 * n) - 1],
            "mean_queue_ms": statistics.mean(queues),
            "cache_hit_rate": hits / n, "node_counts": counts}


def benchmark(seeds=20, count=300):
    if seeds < 1 or count < 1:
        raise ValueError("positive seeds and count required")
    results = {}
    for name, config in SCENARIOS.items():
        trials = []
        for seed in range(seeds):
            trace = make_trace(seed, count, config)
            trials.append({"seed": seed, "policies": {p: simulate(trace, config, p) for p in POLICIES}})
        summary = {p: {metric: statistics.median(t["policies"][p][metric] for t in trials)
                       for metric in ("mean_ms", "median_ms", "p95_ms", "mean_queue_ms", "cache_hit_rate")}
                   for p in POLICIES}
        paired = []
        for t in trials:
            p = t["policies"]
            # Hindsight best baseline per seed is a conservative reference.
            best = min(p[q]["mean_ms"] for q in POLICIES if q != "adaptive")
            paired.append(100 * (best - p["adaptive"]["mean_ms"]) / best)
        results[name] = {"config": config, "summary": summary,
                         "median_gain_vs_best_baseline_pct": statistics.median(paired),
                         "wins_vs_best_baseline": sum(x > 0 for x in paired),
                         "ties_vs_best_baseline": sum(x == 0 for x in paired),
                         "trials": trials}
    return {"experiment": "LUM-007B", "status": "SIMULATION_ONLY",
            "profiles": PROFILES, "seeds": seeds, "requests_per_seed": count,
            "scenarios": results,
            "limitations": ["Synthetic arrivals, prefixes, network and eviction",
                            "Calibration from 15 requests per environment; no held-out device measurements",
                            "Single FIFO worker per node; no batching or real cache introspection",
                            "Predicted queue never corrected by runtime feedback",
                            "No actual network inference, quality or energy measurement"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--out", type=Path, default=Path("lum-007b.json"))
    args = parser.parse_args()
    report = benchmark(args.seeds, args.requests)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: {x: v[x] for x in ("summary", "median_gain_vs_best_baseline_pct",
                                          "wins_vs_best_baseline", "ties_vs_best_baseline")}
                      for k, v in report["scenarios"].items()}, indent=2))


if __name__ == "__main__":
    main()
