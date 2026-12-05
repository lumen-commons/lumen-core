"""Taleb 2026 (arXiv:2612.03869), one-sided binomial inversion."""
import math

def upper(n, m, confidence=.95):
    if type(n) is not int or type(m) is not int or n < 1 or not 0 <= m <= n or not 0 < confidence < 1:
        raise ValueError("Invalid binomial counts/confidence")
    if m == n:
        return 1.0
    if m == 0:
        return -math.expm1(math.log1p(-confidence)/n)
    flip = m > n//2
    k = n-m-1 if flip else m
    target = math.log(confidence if flip else 1-confidence)
    lo, hi = 0., 1.
    for _ in range(60):
        p = (lo+hi)/2
        if p == lo or p == hi:
            break
        lp, lq = math.log(p), math.log1p(-p)
        term = total = n*lq
        for i in range(1, k+1):
            term += math.log(n-i+1)-math.log(i)+lp-lq
            total = max(total,term)+math.log1p(math.exp(-abs(total-term)))
        if min(0.,total) > target:
            lo = p
        else:
            hi = p
    v = (lo+hi)/2
    return 1-v if flip else v

def slot_risk(assigned, online):
    """One observation per IID synthetic time slot, not per object."""
    placements = set(sum(1 << node for node in p) for p in assigned)
    n = len(online)
    if not placements or not n:
        raise ValueError("Empty placement or trace")
    m = sum(any(not (bits & slot) for bits in placements) for slot in online)
    return dict(unit="synthetic holdout slot with any object unavailable",
                n=n, events=m, empirical=m/n, mip50=upper(n,m,.5),
                upper95=upper(n,m,.95), upper99=upper(n,m,.99),
                scope="IID synthetic slots conditional on frozen placements and fixed holdout regime",
                real_world_validated=False)
