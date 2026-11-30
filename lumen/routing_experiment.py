"""LUM-006A: paired synthetic content-routing benchmark, not an Internet router."""
import argparse
import json
import time

import faiss
import numpy as np
from faiss.contrib.e_means import NumpyEmeans
from sklearn.cluster import KMeans, MiniBatchKMeans
import sklearn

POLICIES = ("random", "round_robin", "shortest_latency", "least_loaded",
            "lare", "kmeans_lare", "minibatch_lare", "emeans_lare")
WEIGHTS = np.array([.40, .25, .25, .10], dtype=np.float32)
RETRIES = 3
TIMEOUT_MS = 250.0
OBJECT_BYTES = 65536
SCENARIOS = ("stable", "congested", "distribution_shift")


def fit_clusters(features, k, seed):
    models = {
        "kmeans_lare": KMeans(n_clusters=k, n_init=1, max_iter=25, random_state=seed),
        "minibatch_lare": MiniBatchKMeans(n_clusters=k, n_init=1, max_iter=25,
                                          batch_size=256, random_state=seed),
        "emeans_lare": NumpyEmeans(features.shape[1], k, nepochs=5, seed=seed),
    }
    output = {}
    for name, model in models.items():
        started, cpu = time.perf_counter(), time.process_time()
        if name == "emeans_lare":
            centers, _ = model.train(features)
            _, labels = model.assign(features)
        else:
            model.fit(features)
            centers, labels = model.cluster_centers_, model.predict(features)
        labels = np.asarray(labels).reshape(-1).astype(int)
        centers = np.asarray(centers, dtype=np.float32)
        if labels.shape != (len(features),) or np.any(labels < 0) or np.any(labels >= k):
            raise RuntimeError("Invalid cluster assignments")
        if centers.shape != (k, features.shape[1]) or not np.isfinite(centers).all():
            raise RuntimeError("Invalid centroids")
        output[name] = {
            "centers": centers, "labels": labels,
            "fit_and_assign_wall_seconds": time.perf_counter()-started,
            "fit_and_assign_cpu_seconds": time.process_time()-cpu,
            "training_mse": float(np.mean(np.sum((features-centers[labels])**2, axis=1))),
        }
    return output


def eligible(ids, permitted, awake, load):
    # Consent and resource constraints are hard filters, never score penalties.
    return ids[permitted[ids] & awake[ids] & (load[ids] < .90)]


def choose(policy, ids, permitted, awake, current, rng, request_id, index=None):
    """Return up to three distinct candidates; score is never a substitute for eligibility."""
    ids = np.asarray(ids, dtype=int)
    pool = eligible(ids, permitted, awake, current[:, 1])
    inspected = len(ids)  # all replica eligibility checks, including rejected nodes
    if not len(pool):
        return [], inspected, 0, False
    if policy == "random":
        return rng.permutation(pool)[:RETRIES].tolist(), inspected, 0, False
    if policy == "round_robin":
        ordered = np.roll(np.sort(pool), -(request_id % len(pool)))
        return ordered[:RETRIES].tolist(), inspected, 0, False
    if policy in ("shortest_latency", "least_loaded"):
        column = 0 if policy == "shortest_latency" else 1
        ranked = pool[np.argsort(current[pool, column], kind="stable")]
        return ranked[:RETRIES].tolist(), inspected, len(pool), False
    if policy == "lare":
        ranked = pool[np.argsort(current[pool] @ WEIGHTS, kind="stable")]
        return ranked[:RETRIES].tolist(), inspected, len(pool), False
    if index is None:
        raise ValueError("Missing clustering index")
    centers, labels = index["centers"], index["labels"]
    best_clusters = np.argsort(centers @ WEIGHTS, kind="stable")[:2]
    selected = pool[np.isin(labels[pool], best_clusters)]
    ranked = selected[np.argsort(current[selected] @ WEIGHTS, kind="stable")]
    scored = len(selected) + len(centers)
    fallback = len(ranked) < min(RETRIES, len(pool))
    if fallback:
        rest = pool[~np.isin(pool, selected)]
        rest = rest[np.argsort(current[rest] @ WEIGHTS, kind="stable")]
        ranked = np.concatenate((ranked, rest))
        scored += len(rest)
    return ranked[:RETRIES].tolist(), inspected, scored, fallback


def generate(seed, nodes, requests, scenario):
    rng = np.random.default_rng(seed)
    # Features: normalized latency, load, historical failure risk, inverse bandwidth.
    base = rng.uniform(.03, .85, (nodes, 4)).astype(np.float32)
    base[:, 2] *= .20
    current = base.copy()
    if scenario == "congested":
        affected = rng.choice(nodes, nodes//3, replace=False)
        current[affected, 1] = rng.uniform(.70, 1.0, len(affected))
    elif scenario == "distribution_shift":
        affected = rng.choice(nodes, nodes//2, replace=False)
        current[affected, 0] = 1-current[affected, 0]
        current[affected, 1] = rng.uniform(.40, 1.0, len(affected))
        current[affected, 2] = .25
    permitted = rng.random(nodes) > .05
    # Sleeping and unavailable nodes are never woken by a request.
    awake = rng.random(nodes) > (.12 if scenario == "stable" else .25)
    inventory = [np.sort(rng.choice(nodes, min(128, nodes), replace=False))
                 for _ in range(64)]
    demand = rng.integers(0, len(inventory), requests)
    # Predetermined hidden transient failures, shared by every policy.
    failures = rng.random((requests, nodes)) < current[:, 2]
    return base, current, permitted, awake, inventory, demand, failures


def evaluate(policy, current, permitted, awake, inventory, demand, failures, seed, index=None):
    rng = np.random.default_rng(seed)
    latencies, successful_latencies = [], []
    completed = attempts = failed_attempts = examined = scored = fallbacks = 0
    decision_wall = decision_cpu = 0.0
    selected_nodes = np.zeros(len(current), dtype=int)
    for i, content in enumerate(demand):
        ids = inventory[content]
        t, c = time.perf_counter(), time.process_time()
        picks, checks, scores, fallback = choose(policy, ids, permitted, awake,
                                                current, rng, i, index)
        decision_wall += time.perf_counter()-t
        decision_cpu += time.process_time()-c
        examined += checks
        scored += scores
        fallbacks += fallback
        elapsed = 0.0
        for node in picks:
            if node not in ids or not permitted[node] or not awake[node] or current[node, 1] >= .90:
                raise RuntimeError("Routing eligibility violation")
            attempts += 1
            selected_nodes[node] += 1
            if failures[i, node]:
                failed_attempts += 1
                elapsed += TIMEOUT_MS
                continue
            # Explicit synthetic latency model; no measured network traffic or queues.
            elapsed += 5 + 150*float(current[node, 0]) + 50*float(current[node, 1]) + 25*float(current[node, 3])
            completed += 1
            successful_latencies.append(elapsed)
            break
        latencies.append(elapsed)
    n = len(demand)
    return {
        "requests": n, "completed": completed, "completion_rate": completed/n,
        "attempts": attempts, "failed_attempts": failed_attempts,
        "simulated_p95_success_ms": float(np.percentile(successful_latencies, 95)) if completed else None,
        "simulated_mean_elapsed_ms_all_requests": float(np.mean(latencies)),
        "delivered_payload_bytes": completed*OBJECT_BYTES,
        "eligibility_checks": examined, "cost_evaluations": scored,
        "decision_wall_seconds": decision_wall, "decision_cpu_seconds": decision_cpu,
        "cluster_fallbacks": fallbacks, "max_attempts_to_one_node": int(selected_nodes.max()),
        "eligibility_violations": 0,
    }


def run(nodes=2048, requests=300, seeds=(20261130, 20261131, 20261132), k=16):
    if not 128 <= nodes <= 10000 or not 1 <= requests <= 1000 or not 2 <= k <= nodes//16:
        raise ValueError("Benchmark size outside supported bounds")
    faiss.omp_set_num_threads(1)
    trials = []
    for seed in seeds:
        for scenario in SCENARIOS:
            base, current, consent, awake, inventory, demand, failures = generate(
                seed, nodes, requests, scenario)
            clusters = fit_clusters(base, k, seed)
            for policy in POLICIES:
                index = clusters.get(policy)
                row = evaluate(policy, current, consent, awake, inventory, demand,
                               failures, seed+1, index)
                row.update({"policy": policy, "seed": seed, "scenario": scenario})
                if index:
                    row.update({name: value for name, value in index.items()
                                if name not in ("centers", "labels")})
                else:
                    row.update({"fit_and_assign_cpu_seconds": 0.0,
                                "fit_and_assign_wall_seconds": 0.0, "training_mse": None})
                row["total_router_cpu_seconds"] = row["decision_cpu_seconds"] + row["fit_and_assign_cpu_seconds"]
                trials.append(row)
    summary = {}
    for scenario in SCENARIOS:
        summary[scenario] = {}
        for policy in POLICIES:
            rows = [r for r in trials if r["scenario"] == scenario and r["policy"] == policy]
            summary[scenario][policy] = {
                "completion_rate": sum(r["completed"] for r in rows)/sum(r["requests"] for r in rows),
                "median_trial_p95_success_ms": float(np.median([r["simulated_p95_success_ms"] for r in rows])) if all(r["simulated_p95_success_ms"] is not None for r in rows) else None,
                "median_total_router_cpu_seconds": float(np.median([r["total_router_cpu_seconds"] for r in rows])),
                "cost_evaluations": sum(r["cost_evaluations"] for r in rows),
                "eligibility_checks": sum(r["eligibility_checks"] for r in rows),
                "failed_attempts": sum(r["failed_attempts"] for r in rows),
                "cluster_fallbacks": sum(r["cluster_fallbacks"] for r in rows)}
    gates = {}
    for policy in ("kmeans_lare", "minibatch_lare", "emeans_lare"):
        gates[policy] = {}
        for scenario, rows in summary.items():
            base, trial = rows["lare"], rows[policy]
            a, b = base["median_trial_p95_success_ms"], trial["median_trial_p95_success_ms"]
            gates[policy][scenario] = {
                "completion_within_0_5pp": trial["completion_rate"] >= base["completion_rate"]-.005,
                "p95_within_5_percent": a is not None and b is not None and b <= 1.05*a,
                "lower_total_router_cpu": trial["median_total_router_cpu_seconds"] < base["median_total_router_cpu_seconds"]}
        gates[policy]["passes_all_scenarios"] = all(all(v.values()) for v in gates[policy].values())
    return {"experiment": "LUM-006A", "scope": "synthetic_application_level_routing",
            "nodes": nodes, "requests_per_trial": requests, "clusters": k, "seeds": list(seeds),
            "faiss_version": faiss.__version__, "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__, "energy_wh": None, "carbon_gco2e": None,
            "real_network_validated": False, "summary": summary, "decision_gates": gates, "trials": trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=2048)
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--clusters", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(run(args.nodes, args.requests, k=args.clusters), indent=2))
