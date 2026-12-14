"""LUM-016E: paired conservative calibration on a fresh RouterBench split."""
import argparse
import ast
import hashlib
import json
import math
import unittest
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

MARGIN=.02
ALPHA=.025
THRESHOLDS=(-.15,-.10,-.05,-.02,0.,.02,.05,.10,.15)
LAMBDAS=(0.,.01,.03,.1,.3,1.,3.,10.)

def key(s):
    return hashlib.sha256(' '.join(s.split()).encode()).hexdigest()

def lcb(delta, alpha):
    """Empirical Bernstein for independent bounded paired differences in [-1,1]."""
    d=np.asarray(delta,float)
    if len(d)<2 or not np.isfinite(d).all() or np.max(np.abs(d))>1 or not 0<alpha<1:
        raise ValueError('invalid calibration')
    a=math.log(2/alpha)
    return float(d.mean()-math.sqrt(2*d.var(ddof=1)*a/len(d))-14*a/(3*(len(d)-1)))

def load(perf, price, old):
    prices={}
    for m,c in price[['model','cost']].itertuples(index=False,name=None):
        d=ast.literal_eval(c)
        if isinstance(d,dict):
            p=(float(d['input'])+float(d['output']))/2
        elif isinstance(d,(int,float)) and not isinstance(d,bool) and math.isfinite(d) and d>0:
            # Dataset card documents parameter count (billions) and conversion.
            p=next((v for cap,v in ((4,.10),(8,.20),(21,.30),(41,.80),(80,.90),(110,1.80)) if d<=cap),1.80+.03*(d-110))
        else:
            raise ValueError(f'unsupported pricing for {m}: {d!r}')
        if not math.isfinite(p) or p<=0:
            raise ValueError(f'invalid price for {m}')
        if m in prices and prices[m]!=p:
            raise ValueError(f'conflicting pricing for {m}: {prices[m]} vs {p}')
        prices[m]=p
    models=sorted(prices)
    if len(models)!=11 or not np.isfinite(list(prices.values())).all() or min(prices.values())<=0:
        raise ValueError(f'invalid candidate costs: {len(models)} distinct models: {models}')
    blocked={key(s) for s in old if isinstance(s,str)}
    by_key={}; duplicates=set(); overlap=set()
    for p,domain,names,scores in perf[['prompt','dataset','models_name','models_performance']].itertuples(index=False,name=None):
        if not isinstance(p,str) or not p.strip(): raise ValueError('invalid prompt')
        k=key(p)
        if k in blocked:
            overlap.add(k); continue
        if k in by_key:
            duplicates.add(k); continue
        if len(names)!=len(models) or set(names)!=set(models) or len(scores)!=len(names):
            raise ValueError('invalid candidate panel')
        d=dict(zip(names,scores))
        a=np.array([d[m] for m in models],float)
        if not np.isfinite(a).all() or np.any(a<0) or np.any(a>1):
            raise ValueError('expected native scores in [0,1]; no automatic rescaling')
        by_key[k]=(p,str(domain),a)
    for k in duplicates: by_key.pop(k)
    keys=sorted(by_key)
    prompts,domains,q=zip(*(by_key[k] for k in keys))
    return np.array(keys),np.array(prompts),np.array(domains),np.stack(q),np.array([prices[m] for m in models]),models,{'removed_exact_previous_prompts':len(overlap),'removed_duplicate_prompt_groups':len(duplicates)}

def safe_pick(pred, price, ref, threshold):
    """Default to reference unless cheaper action clears predicted paired delta."""
    a=np.full(len(pred),ref,dtype=int)
    for m in np.argsort(price)[::-1]:
        if price[m]<price[ref]:
            a[pred[:,m]>=threshold]=m
    return a

def select(policies,q,price,ref):
    idx=np.arange(len(q)); baseline=q[:,ref]
    alpha=ALPHA/len(policies)
    out={}
    for name,a in policies.items():
        d=q[idx,a]-baseline
        lb=0. if np.all(a==ref) else lcb(d,alpha)
        out[name]=(lb,float(price[a].mean()),float(d.mean()))
    chosen={}
    for family in ('fixed','utility','length','safe','mix'):
        names=[n for n in out if n.startswith(family+':') and out[n][0]>=-MARGIN]
        chosen[family]=min(names,key=lambda n:(out[n][1],n)) if names else 'reference'
    return chosen,out

def run(keys,prompts,domains,q,price,models):
    buckets=np.array([int(k[:8],16)%100 for k in keys])
    tr=buckets<50; ca=(buckets>=50)&(buckets<75); te=buckets>=75
    if min(tr.sum(),ca.sum(),te.sum())<100: raise ValueError('insufficient sample')
    ref=int(q[tr].mean(0).argmax()); rel=price/price[ref]
    delta=q[tr]-q[tr,ref,None]
    vector=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=20000,sublinear_tf=True)
    x=vector.fit_transform(prompts[tr])
    ridge=Ridge(alpha=10.,solver='lsqr').fit(x,delta)
    edges=np.quantile([len(s) for s in prompts[tr]],[.25,.5,.75])
    bins=np.searchsorted(edges,[len(s) for s in prompts[tr]],side='right')
    means=np.stack([delta[bins==b].mean(0) if np.any(bins==b) else delta.mean(0) for b in range(4)])
    cheapest=int(price.argmin())
    def candidates(mask):
        start=perf_counter(); pred=np.clip(ridge.predict(vector.transform(prompts[mask])),-1,1); pred[:,ref]=0
        seconds=perf_counter()-start
        n=mask.sum(); length=means[np.searchsorted(edges,[len(s) for s in prompts[mask]],side='right')]
        random=np.array([int(k[8:16],16)/2**32 for k in keys[mask]])
        out={'reference':np.full(n,ref)}
        for m in range(len(models)): out[f'fixed:{m}']=np.full(n,m)
        for t in THRESHOLDS: out[f'safe:{t}']=safe_pick(pred,price,ref,t)
        for l in LAMBDAS:
            out[f'utility:{l}']=(pred-l*rel).argmax(1)
            out[f'length:{l}']=(length-l*rel).argmax(1)
        for p in (.05,.10,.20,.30,.40,.50,.75,1.):
            out[f'mix:{p}']=np.where(random<p,cheapest,ref)
        return out,seconds
    cp,_=candidates(ca); chosen,bounds=select(cp,q[ca],price,ref)
    # Test outcomes are accessed only after all choices have been frozen.
    tp,secs=candidates(te); tq=q[te]; n=len(tq); idx=np.arange(n); results={}
    for family,name in {'reference':'reference',**chosen}.items():
        a=tp[name]; d=tq[idx,a]-tq[:,ref]
        # Joint 95% across the predeclared primary safe-policy endpoints.
        # Other methods' intervals are descriptive, not jointly adjusted.
        diff=0. if np.all(a==ref) else lcb(d,.025)
        saving=1-price[a]/price[ref]
        # Saving may be negative (expensive policies). Rescale to [-1,1].
        scale=max(1.,float(rel.max()-1))
        sb=0. if np.all(a==ref) else lcb(saving/scale,.025)*scale
        results[family]={'policy':name,'quality':float(tq[idx,a].mean()),'delta':float(d.mean()),'quality_lcb':diff,'proxy_price_per_million_tokens':float(price[a].mean()),'savings':float(saving.mean()),'savings_lcb':sb,'reference_fraction':float(np.mean(a==ref)), 'calibration_lcb':bounds[name][0], 'routes':{models[m]:int(np.sum(a==m)) for m in range(len(models))}}
    r=results['safe']
    return {'models':models,'reference_model':models[ref],'n_fit':int(tr.sum()),'n_cal':int(ca.sum()),'n_test':int(te.sum()),'candidates':len(cp),'results':results,'reference_gate_met':bool(r['quality_lcb']>=-MARGIN and r['savings_lcb']>=.30),'batch_gate_seconds':secs,'test_domains':{str(d):int(np.sum(domains[te]==d)) for d in np.unique(domains[te])},'scope':'equal input/output token price proxy; not actual request costs, latency or energy; independent-query assumption; no claim of beating published routers'}

class Tests(unittest.TestCase):
    def test_reference_fallback(self):
        p=np.array([2.,1.,.5]); a=safe_pick(np.array([[0.,-.1,-.2],[0.,.1,.2]]),p,0,0.)
        np.testing.assert_array_equal(a,[0,2])
    def test_risk_gate(self):
        q=np.tile([1.,0.],(1000,1)); a=np.zeros(1000,int); b=np.ones(1000,int)
        c,_=select({'reference':a,'safe:0':b},q,np.array([2.,1.]),0)
        self.assertEqual(c['safe'],'reference')
    def test_bound(self):
        self.assertLess(lcb(np.zeros(100),.025),0)
        self.assertGreater(lcb(np.ones(10000)*.3,.025),.29)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--perf'); p.add_argument('--price'); p.add_argument('--previous-train'); p.add_argument('--previous-test'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test:
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(): raise SystemExit(1)
        return
    paths=[a.perf,a.price,a.previous_train,a.previous_test]
    if not all(paths): p.error('four data files required')
    old=pd.concat([pd.read_parquet(x,columns=['query']) for x in paths[2:]])['query']
    *data,attrition=load(pd.read_parquet(a.perf,columns=['prompt','dataset','models_name','models_performance']),pd.read_parquet(a.price),old)
    out=run(*data); out['attrition']=attrition
    out['sha256']={x:hashlib.file_digest(open(x,'rb'),'sha256').hexdigest() for x in paths}
    print(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__': main()
