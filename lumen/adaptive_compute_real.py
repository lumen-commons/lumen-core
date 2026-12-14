"""LUM-016B: real CPU classification pilot, not an LLM or energy benchmark."""
import json
from time import process_time_ns
from statistics import median

import numpy as np
from scipy.stats import beta
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

EDGES = np.array([0., .5, .75, .9, .98, 1.00001])
TARGET = .95
ALPHA = .05


def lower(k, n, alpha):
    return float(beta.ppf(alpha, k, n-k+1)) if k else 0.


def calibrate(conf, ok):
    bins = np.searchsorted(EDGES[1:], conf, side='right')
    bounds = []
    for i in range(len(EDGES)-1):
        mask = bins == i
        n = int(mask.sum())
        k = int(ok[mask].sum())
        bounds.append({'n': n, 'k': k, 'lower': lower(k, n, ALPHA/(len(EDGES)-1))})
    return bounds


def run():
    X, y = load_digits(return_X_y=True)
    tr, rest = train_test_split(np.arange(len(y)), test_size=.4, random_state=16, stratify=y)
    ca, te = train_test_split(rest, test_size=.5, random_state=17, stratify=y[rest])
    small = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, random_state=16))
    large = make_pipeline(StandardScaler(), SVC(C=10, gamma='scale'))
    small.fit(X[tr], y[tr]); large.fit(X[tr], y[tr])
    p = small.predict_proba(X[ca]); conf = p.max(axis=1)
    sp = small.classes_[p.argmax(axis=1)]; lp = large.predict(X[ca])
    bounds = calibrate(conf, sp == y[ca])
    accepted = {i for i,b in enumerate(bounds) if b['lower'] >= TARGET}
    candidates = []
    for t in np.linspace(0, 1.01, 102):
        pred = np.where(conf >= t, sp, lp)
        if np.mean(pred == y[ca]) >= TARGET:
            candidates.append((float(np.mean(conf < t)), float(t)))
    threshold = min(candidates)[1] if candidates else 1.01

    def predict(x, mode):
        if mode == 'large':
            return large.predict(x)[0], 1
        pr = small.predict_proba(x)[0]; c = float(pr.max())
        label = small.classes_[pr.argmax()]
        if mode == 'small':
            return label, 0
        accept = (c >= threshold if mode == 'threshold' else
                  int(np.searchsorted(EDGES[1:], c, side='right')) in accepted)
        return (label, 0) if accept else (large.predict(x)[0], 1)

    modes = ['small','large','threshold','calibrated']
    results = {m: {'cpu_ms': [], 'success': [], 'escalations': []} for m in modes}
    rng = np.random.default_rng(18)
    for m in modes:
        predict(X[te[:1]], m)
    for _ in range(3):
        for idx in rng.permutation(te):
            for m in rng.permutation(modes):
                x = X[idx:idx+1]
                start = process_time_ns()
                label, escalated = predict(x, m)
                elapsed = (process_time_ns()-start)/1e6
                results[m]['cpu_ms'].append(elapsed)
                results[m]['success'].append(int(label == y[idx]))
                results[m]['escalations'].append(escalated)
    summary = {}
    for m,r in results.items():
        n = len(te); k = sum(r['success'])//3
        summary[m] = {'correct': k, 'n': n, 'accuracy': k/n,
                      'holdout_lower_95_unadjusted': lower(k,n,.05),
                      'large_model_fraction': float(np.mean(r['escalations'])),
                      'median_cpu_ms': median(r['cpu_ms']),
                      'cpu_ms_per_success': sum(r['cpu_ms'])/sum(r['success'])}
    return {'train': len(tr), 'calibration': len(ca), 'holdout': len(te),
            'bounds': bounds, 'accepted_bins': sorted(accepted), 'threshold': threshold,
            'results': summary, 'scope': 'CPU process time; not joules; repeated timings not independent accuracy samples'}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
