"""LUM-003C: train-only replica placement on synthetic availability traces."""
import argparse
from itertools import combinations, product
import json
import random
from lumen.rare_event_risk import slot_risk

DOMAINS = 5
NODES = 10
MIN_COPIES = 3
MAX_COPIES = 5
TARGET = 0.995
OBJECTS = 40
OBJECT_BYTES = 65536
SCENARIOS = {
    # (domain outage probability, independent node outage probability)
    "stable": ((0.03, 0.10), (0.03, 0.10)),
    "intermittent": ((0.12, 0.24), (0.12, 0.24)),
    "distribution_shift": ((0.03, 0.10), (0.24, 0.35)),
}


def trace(seed, slots, domain_down, node_down):
    rng = random.Random(seed)
    online = []
    for _ in range(slots):
        domain_up = [rng.random() >= domain_down for _ in range(DOMAINS)]
        online.append(sum(1 << node for node in range(NODES)
                          if domain_up[node // 2] and rng.random() >= node_down))
    return online


def candidates(copies):
    return [tuple(2 * domain + offset for domain, offset in zip(domains, offsets))
            for domains in combinations(range(DOMAINS), copies)
            for offsets in product(range(2), repeat=copies)]


def mask(placement):
    return sum(1 << node for node in placement)


def available_count(placement, online):
    bits = mask(placement)
    return sum(bool(bits & slot) for slot in online)


def choose_adaptive(training, target=TARGET):
    if not training or not 0 < target <= 1:
        raise ValueError("Invalid training trace or target")
    # No held-out observations are accepted by this function.
    for copies in range(MIN_COPIES, MAX_COPIES + 1):
        scored = [(available_count(p, training), p) for p in candidates(copies)]
        good = [p for hits, p in scored if hits / len(training) >= target]
        if good:
            return good, True
    # Keep the largest allowed redundancy; explicitly report a missed target.
    best = max(hits for hits, _ in scored)
    return [p for hits, p in scored if hits == best], False


def placements(pool, count, seed):
    if not pool:
        raise ValueError("Empty placement pool")
    rng = random.Random(seed)
    pool = list(pool)
    rng.shuffle(pool)
    return [pool[i % len(pool)] for i in range(count)]


def evaluate(assigned, online, target=TARGET):
    if not assigned or not online:
        raise ValueError("Empty placement or trace")
    counts = [available_count(p, online) for p in assigned]
    node_loads = [sum(node in p for p in assigned) for node in range(NODES)]
    total = len(assigned) * len(online)
    stored = sum(len(p) for p in assigned) * OBJECT_BYTES
    worst = min(counts) / len(online)
    return {
        "rare_event_risk": slot_risk(assigned, online),
        "mean_availability": sum(counts) / total,
        "worst_object_availability": worst,
        "all_objects_meet_target": worst >= target,
        "object_slot_observations": total,
        "available_object_slots": sum(counts),
        "replicas_per_object": sorted(set(map(len, assigned))),
        "stored_payload_bytes": stored,
        "initial_replication_payload_bytes": stored,
        "max_objects_on_node": max(node_loads),
        "node_object_counts": node_loads,
        "min_distinct_domains": min(len({n // 2 for n in p}) for p in assigned),
        "survives_any_two_domain_outages_if_other_nodes_online":
            all(len({n // 2 for n in p}) >= 3 for p in assigned),
    }


def run(train_slots=600, test_slots=2000, seed=20261130):
    if not 100 <= train_slots <= 10000 or not 100 <= test_slots <= 20000:
        raise ValueError("Trace lengths out of bounds")
    results = {}
    for index, (name, (train_params, test_params)) in enumerate(SCENARIOS.items()):
        s = seed + index * 100
        training = trace(s, train_slots, *train_params)
        pool, train_met = choose_adaptive(training)
        # Freeze placement before generating the independent evaluation trace.
        policies = {"fixed_3": placements(candidates(3), OBJECTS, s+2),
                    "fixed_5": placements(candidates(5), OBJECTS, s+3),
                    "adaptive": placements(pool, OBJECTS, s+4)}
        holdout = trace(s+1, test_slots, *test_params)
        metrics = {k: evaluate(p, holdout) for k, p in policies.items()}
        adaptive = metrics["adaptive"]
        baseline = metrics["fixed_5"]
        adaptive["storage_reduction_vs_fixed_5"] = (
            1-adaptive["stored_payload_bytes"]/baseline["stored_payload_bytes"])
        adaptive["training_all_selected_placements_meet_target"] = train_met
        adaptive["passes_held_out_target_with_storage_savings"] = (
            adaptive["all_objects_meet_target"] and
            baseline["all_objects_meet_target"] and
            adaptive["storage_reduction_vs_fixed_5"] > 0)
        results[name] = {"training_parameters": list(train_params),
                         "holdout_parameters": list(test_params),
                         "policies": metrics}
    return {"experiment": "LUM-003C", "scope": "synthetic_availability_model",
            "seed": seed, "training_slots": train_slots, "holdout_slots": test_slots,
            "nodes": NODES, "assumed_failure_domains": DOMAINS,
            "objects": OBJECTS, "object_bytes": OBJECT_BYTES,
            "availability_target_per_object": TARGET,
            "energy_wh": None, "carbon_gco2e": None,
            "environmental_superiority_established": False,
            "real_world_availability_validated": False,
            "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-slots", type=int, default=600)
    parser.add_argument("--test-slots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    print(json.dumps(run(args.train_slots, args.test_slots, args.seed), indent=2))
