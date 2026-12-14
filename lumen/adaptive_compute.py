"""LUM-016A: synthetic, one-shot, risk-constrained resource routing."""
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    group: int
    success: tuple
    energy: tuple


ACTIONS = ('small', 'medium', 'large')
# Illustrative synthetic probabilities and costs; not hardware measurements.
PROBS = ((.99, .995, .999), (.75, .99, .999), (.45, .80, .995))
COSTS = (1., 3., 9.)


def generate(n, seed, shift=0.):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        g = rng.randrange(3)
        u = rng.random()  # correlated counterfactual outcomes
        rows.append(Sample(g, tuple(u < max(0., p-shift) for p in PROBS[g]),
                           tuple(c*rng.uniform(.8, 1.2) for c in COSTS)))
    return rows


def fit(rows, risk=.05, alpha=.05):
    if not 0 < risk < 1 or not 0 < alpha < 1:
        raise ValueError('risk and alpha must be between zero and one')
    policy, bounds = {}, {}
    for g in range(3):
        group = [r for r in rows if r.group == g]
        if not group:
            policy[g], bounds[g] = None, ()
            continue
        n = len(group)
        # Simultaneous one-sided Hoeffding bounds over nine fixed candidates.
        margin = math.sqrt(math.log(9/alpha)/(2*n))
        lower = tuple(max(0., sum(r.success[a] for r in group)/n-margin)
                      for a in range(3))
        bounds[g] = lower
        eligible = [a for a in range(3) if lower[a] >= 1-risk]
        policy[g] = min(eligible, key=lambda a: sum(r.energy[a] for r in group)) if eligible else None
    return policy, bounds


def evaluate(rows, policy):
    if not rows:
        raise ValueError('empty evaluation')
    energy = successes = abstentions = 0
    group_counts = {g: [0, 0] for g in range(3)}
    for r in rows:
        group_counts[r.group][1] += 1
        a = policy.get(r.group)
        if a is None:
            abstentions += 1
            continue
        energy += r.energy[a]
        successes += int(r.success[a])
        group_counts[r.group][0] += int(r.success[a])
    return {'requests': len(rows), 'success_rate': successes/len(rows),
            'abstentions': abstentions, 'energy_per_request': energy/len(rows),
            'energy_per_success': energy/successes if successes else None,
            'group_success': {g: k/n if n else None for g, (k,n) in group_counts.items()}}


def run():
    policy, bounds = fit(generate(30000, 101))
    policies = {'adaptive': policy, 'always_small': dict.fromkeys(range(3), 0),
                'always_medium': dict.fromkeys(range(3), 1),
                'always_large': dict.fromkeys(range(3), 2),
                'fixed_heuristic': {0:0, 1:1, 2:2}}
    return {'policy': policy, 'calibration_lower': bounds,
            'holdout': {name: evaluate(generate(10000, 202), p) for name,p in policies.items()},
            'shifted_holdout': {name: evaluate(generate(10000, 303, .10), p) for name,p in policies.items()}}


if __name__ == '__main__':
    import json
    print(json.dumps(run(), indent=2))
