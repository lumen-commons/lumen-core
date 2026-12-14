"""LUM-016D: offline xRouteBench replay; no live calls or electrical measurements."""
import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

MARGIN = .02
LAMBDAS = (0., .01, .03, .1, .3, 1., 3., 10.)


def prompt_key(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def prepare(rows, prices, models):
    prices = prices.set_index('model_name', verify_integrity=True)
    if not set(models) <= set(prices.index):
        raise ValueError('missing prices')
    rows = rows.copy()
    # Only query/model identify the panel; task metadata is not used by any policy.
    # Missing optional metadata must not discard otherwise valid observations.
    missing = rows[['query','model_name']].isna().sum()
    if missing.any():
        raise ValueError(f'missing required identifiers: {missing.to_dict()}')
    rows['key'] = rows['query'].map(prompt_key)
    rows = rows.merge(prices[['input_price_per_1m','output_price_per_1m']], left_on='model_name', right_index=True, validate='many_to_one')
    raw = rows[['performance','input_tokens','output_tokens','input_price_per_1m','output_price_per_1m','response_time']].to_numpy(float)
    if not np.isfinite(raw).all() or (raw < 0).any() or (raw[:,0] > 1).any():
        raise ValueError('invalid score, token count, price or latency')
    rows['cost'] = (rows.input_tokens*rows.input_price_per_1m + rows.output_tokens*rows.output_price_per_1m)/1e6
    # Drop ambiguous repeated prompts and incomplete panels; report attrition.
    prompts, keys, scores, costs, latencies = [], [], [], [], []
    for key, block in rows.groupby('key', sort=True):
        if len(block) != len(models) or set(block.model_name) != set(models):
            continue
        b = block.set_index('model_name').loc[models]
        prompts.append(str(b['query'].iloc[0])); keys.append(key)
        scores.append(b.performance.to_numpy(float)); costs.append(b.cost.to_numpy(float)); latencies.append(b.response_time.to_numpy(float))
    if not keys: raise ValueError('no complete query panels')
    return dict(prompts=np.array(prompts), keys=np.array(keys), scores=np.array(scores), costs=np.array(costs), latency=np.array(latencies), dropped=int(rows.key.nunique()-len(keys)))


def subset(data, mask):
    return {k:v[mask] for k,v in data.items() if k != 'dropped'}


def evaluate(train, test, models):
    overlap = set(train['keys']) & set(test['keys'])
    test = subset(test, ~np.isin(test['keys'], list(overlap)))
    if len(test['keys']) < 2: raise ValueError('insufficient disjoint test prompts')
    # Deterministic split at normalized prompt level; official test never used for fit/selection.
    calmask = np.array([int(k[:8],16)%4==0 for k in train['keys']])
    fit, cal = subset(train, ~calmask), subset(train, calmask)
    if min(len(fit['keys']),len(cal['keys'])) < 2: raise ValueError('insufficient fit/calibration prompts')
    n = len(models); best = int(fit['scores'].mean(0).argmax())
    scale = max(float(fit['costs'].mean()),1e-12)
    # Score and cost predictions use prompt text only, not task_name or held-out responses.
    vector = TfidfVectorizer(ngram_range=(1,2), max_features=12000, min_df=2, sublinear_tf=True)
    X = vector.fit_transform(fit['prompts'])
    score = Ridge(alpha=10., solver='lsqr').fit(X,fit['scores'])
    cost = Ridge(alpha=10., solver='lsqr').fit(X,fit['costs']/scale)
    edges = np.quantile([len(p) for p in fit['prompts']], [.25,.5,.75])
    buckets = np.searchsorted(edges,[len(p) for p in fit['prompts']],side='right')
    bucket_q, bucket_c = [], []
    for b in range(4):
        mask = buckets==b
        bucket_q.append(fit['scores'][mask].mean(0) if mask.any() else fit['scores'].mean(0))
        bucket_c.append(fit['costs'][mask].mean(0)/scale if mask.any() else fit['costs'].mean(0)/scale)
    def candidates(data):
        t=perf_counter(); xx=vector.transform(data['prompts']); q=np.clip(score.predict(xx),0,1); c=np.maximum(cost.predict(xx),0); elapsed=perf_counter()-t
        bins=np.searchsorted(edges,[len(p) for p in data['prompts']],side='right')
        bq=np.asarray(bucket_q)[bins]; bc=np.asarray(bucket_c)[bins]
        out={f'fixed:{i}':np.full(len(bins),i) for i in range(n)}
        for lam in LAMBDAS:
            out[f'length:{lam}']=(bq-lam*bc).argmax(1)
            out[f'learned:{lam}']=(q-lam*c).argmax(1)
        return out,elapsed
    def metrics(data, a):
        idx=np.arange(len(a)); q=data['scores'][idx,a]; c=data['costs'][idx,a]; l=data['latency'][idx,a]
        return q,c,l
    cp,_=candidates(cal); ref=f'fixed:{best}'
    target=metrics(cal,cp[ref])[0].mean()-MARGIN
    def select(prefix):
        eligible=[]
        for name,a in cp.items():
            if name.startswith(prefix):
                q,c,_=metrics(cal,a)
                if q.mean()>=target: eligible.append((c.mean(),name))
        return min(eligible)[1] if eligible else None
    selected={'reference':ref,'fixed':select('fixed:'),'length':select('length:'),'learned':select('learned:')}
    tp,seconds=candidates(test)
    # Paired one-sided percentile bootstrap, exploratory, assumes independent queries.
    rng=np.random.default_rng(1604); nr=len(test['keys']); idx=rng.integers(nr,size=(1500,nr))
    rq,rc,_=metrics(test,tp[ref]); results={}
    for kind,name in selected.items():
        if name is None: results[kind]=None; continue
        q,c,l=metrics(test,tp[name]); d=q-rq
        savings=1-c.mean()/rc.mean() if rc.mean()>0 else None
        denom=rc[idx].mean(1); valid=denom>0
        sb=1-c[idx].mean(1)[valid]/denom[valid]
        results[kind]={'policy':name,'quality':float(q.mean()),'usd_per_query':float(c.mean()),'recorded_latency_s_mean':float(l.mean()),'quality_delta':float(d.mean()),'quality_delta_lower_97_5':float(np.quantile(d[idx].mean(1),.025)), 'cost_savings':float(savings) if savings is not None else None,'savings_lower_97_5':float(np.quantile(sb,.025)) if len(sb)==len(denom) else None}
    r=results['learned']; gate=bool(r and r['quality_delta_lower_97_5']>=-MARGIN and r['savings_lower_97_5'] is not None and r['savings_lower_97_5']>=.30)
    return {'models':models,'n_fit':len(fit['keys']),'n_cal':len(cal['keys']),'n_test':nr,'overlap_removed':len(overlap),'selected':selected,'results':results,'reference_gate_met':gate,'batch_text_gate_seconds':seconds,'scope':'offline replay, no energy; gate overhead not included in recorded model cost/latency; reference gate is not proof against alternative routers'}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--train',required=True); p.add_argument('--test',required=True); p.add_argument('--prices',required=True); args=p.parse_args()
    prices=pd.read_parquet(args.prices); models=sorted(prices.model_name.tolist())
    train=prepare(pd.read_parquet(args.train),prices,models); test=prepare(pd.read_parquet(args.test),prices,models)
    out=evaluate(train,test,models); out['dropped_incomplete_or_duplicate']={'train':train['dropped'],'test':test['dropped']}
    out['sha256']={k:hashlib.sha256(open(getattr(args,k),'rb').read()).hexdigest() for k in ('train','test','prices')}
    print(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__': main()
