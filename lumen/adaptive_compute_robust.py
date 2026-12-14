"""LUM-016F: offline request-cost replay with held-out robustness evaluation."""
import hashlib
import json
import math
import unittest
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

REV="03bd3da2c3bb4a998f73d285c8853c721697e3cb"
MARGIN=.02
THRESHOLDS=(-.10,-.05,-.02,0.,.02,.05,.10,.15)
LAMBDAS=(0.,.01,.03,.1,.3,1.,3.,10.)

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def norm(s):
    return digest(' '.join(s.split()))

def read_rows(ds, models=None):
    rows=[]
    for r in ds:
        ids=list(r['model_ids'])
        if models is None: models=sorted(ids)
        if len(ids)!=len(set(ids)) or set(ids)!=set(models):
            raise ValueError('inconsistent model panel')
        order=[ids.index(m) for m in models]
        x=np.asarray(r['embedding'],float)
        q=np.asarray(r['performance'],float)[order]
        c=np.asarray(r['cost_cny'],float)[order]
        if x.shape!=(1024,) or not np.isfinite(x).all() or not np.isfinite(q).all() or not np.isfinite(c).all() or np.any((q<0)|(q>1)) or np.any(c<0):
            raise ValueError('invalid embedding, score or cost')
        p=r['query_text']
        if not isinstance(p,str) or not p.strip(): raise ValueError('missing query')
        g=str(r['source_dataset'])+':'+str(r['source_sample_id']) if r.get('source_sample_id') not in (None,'') else str(r.get('base_query_id') or r['query_id'])
        rows.append((norm(p),g,str(r['evaluation_type']),x,q,c))
    if not rows: raise ValueError('empty split')
    h,g,t,x,q,c=zip(*rows)
    return dict(h=np.array(h),g=np.array(g),t=np.array(t),x=np.stack(x),q=np.stack(q),c=np.stack(c)),models

def sub(d,m):
    return {k:v[m] for k,v in d.items()}

def lcb(d,alpha):
    d=np.asarray(d,float)
    if len(d)<2 or not np.isfinite(d).all() or np.max(np.abs(d))>1.00000001:
        raise ValueError('invalid paired differences')
    a=math.log(2/alpha)
    return float(d.mean()-math.sqrt(2*d.var(ddof=1)*a/len(d))-14*a/(3*(len(d)-1)))

def safe_pick(d,c,ref,t):
    ok=(d>=t)&(c<c[:,ref,None])
    ok[:,ref]=True
    return np.where(ok,c,np.inf).argmin(1)

def policies(pred,knn,ref,scale):
    n,m=pred.shape[0],pred.shape[1]//2
    d=np.clip(pred[:,:m],-1,1); d[:,ref]=0
    c=np.maximum(pred[:,m:],0)
    kd=np.clip(knn[:,:m],-1,1); kd[:,ref]=0
    kc=np.maximum(knn[:,m:],0)
    out={'reference':np.full(n,ref)}
    for j in range(m): out[f'fixed:{j}']=np.full(n,j)
    for t in THRESHOLDS: out[f'safe:{t}']=safe_pick(d,c,ref,t)
    for l in LAMBDAS:
        out[f'utility:{l}']=(d-l*c/scale).argmax(1)
        out[f'knn:{l}']=(kd-l*kc/scale).argmax(1)
    return out

def select(p,d,ref):
    idx=np.arange(len(d['q'])); base=d['q'][:,ref]
    alpha=.05/len(p); stats={}
    for name,a in p.items():
        delta=d['q'][idx,a]-base
        stats[name]=(0. if np.all(a==ref) else lcb(delta,alpha),float(d['c'][idx,a].mean()))
    chosen={}
    for family in ('fixed','utility','knn','safe'):
        names=['reference']+[n for n in p if n.startswith(family+':') and stats[n][0]>=-MARGIN]
        chosen[family]=min(names,key=lambda n:(stats[n][1],n))
    return chosen,stats

def report(d,a,ref,seed):
    n=len(a); idx=np.arange(n); q=d['q'][idx,a]; c=d['c'][idx,a]
    rq=d['q'][:,ref]; rc=d['c'][:,ref]
    if rc.mean()<=0: raise ValueError('zero reference cost')
    _,g=np.unique(d['g'],return_inverse=True)
    count=int(g.max())+1
    if count<2: raise ValueError('insufficient source groups')
    diff=np.bincount(g,weights=q-rq); cost=np.bincount(g,weights=c); base=np.bincount(g,weights=rc); sizes=np.bincount(g)
    rng=np.random.default_rng(seed); db=[]; sb=[]
    for _ in range(1500):
        s=rng.integers(count,size=count)
        b=base[s].sum()
        if b<=0: raise ValueError('zero bootstrap reference cost')
        db.append(diff[s].sum()/sizes[s].sum())
        sb.append(1-cost[s].sum()/b)
    return dict(n=n,source_groups=count,quality=float(q.mean()),reference_quality=float(rq.mean()),delta=float((q-rq).mean()),quality_lcb=float(np.quantile(db,.0125)),cost_cny=float(c.mean()),reference_cost_cny=float(rc.mean()),saving=float(1-c.mean()/rc.mean()),saving_lcb=float(np.quantile(sb,.0125)),reference_fraction=float(np.mean(a==ref)))

def run(train,test,models):
    # Source-level split prevents matching source items crossing fit/calibration.
    # Exact repeated text is removed from train entirely, independently of labels.
    h,counts=np.unique(train['h'],return_counts=True)
    train=sub(train,~np.isin(train['h'],h[counts>1]))
    calmask=np.array([int(digest(s)[:8],16)%100>=50 for s in train['g']])
    fit,cal=sub(train,~calmask),sub(train,calmask)
    # Remove test requests matching any training query or source item, not by outcomes.
    keep=~(np.isin(test['h'],train['h'])|np.isin(test['g'],train['g']))
    dropped=int((~keep).sum()); test=sub(test,keep)
    if min(len(fit['q']),len(cal['q']),len(test['q']))<100: raise ValueError('insufficient split')
    ref=int(fit['q'].mean(0).argmax())
    scale=float(fit['c'][:,ref].mean())
    if scale<=0: raise ValueError('zero train reference cost')
    labels=np.column_stack([fit['q']-fit['q'][:,ref,None],fit['c']])
    ridge=Ridge(alpha=10.).fit(fit['x'],labels)
    knn=KNeighborsRegressor(n_neighbors=32,metric='cosine',algorithm='brute').fit(fit['x'],labels)
    cp=policies(ridge.predict(cal['x']),knn.predict(cal['x']),ref,scale)
    chosen,stats=select(cp,cal,ref)
    # Choices are frozen before accessing test outcome arrays.
    tp=policies(ridge.predict(test['x']),knn.predict(test['x']),ref,scale)
    results={}
    for j,t in enumerate(('standard','robust')):
        mask=test['t']==t
        if mask.sum()<100: raise ValueError('missing evaluation population')
        results[t]={}
        for family,name in {'reference':'reference',**chosen}.items():
            r=report(sub(test,mask),tp[name][mask],ref,16060+j)
            r['policy']=name; r['calibration_lcb']=stats[name][0]
            results[t][family]=r
    gate=all(v['safe']['quality_lcb']>=-MARGIN and v['safe']['saving_lcb']>=.30 for v in results.values())
    return dict(revision=REV,reference=models[ref],models=models,n_fit=len(fit['q']),n_cal=len(cal['q']),n_test=len(test['q']),test_overlap_removed=dropped,candidates=len(cp),chosen=chosen,results=results,primary_gate=bool(gate),scope='offline benchmark costs; encoding/routing overhead excluded; source-cluster bootstrap approximate; calibration assumes independent rows')

class Tests(unittest.TestCase):
    def test_reference_fallback(self):
        a=safe_pick(np.array([[0.,-.1],[0.,.1]]),np.array([[2.,1.],[2.,1.]]),0,0.)
        np.testing.assert_array_equal(a,[0,1])
    def test_rejects_bad_policy(self):
        d={'q':np.tile([1.,0.],(500,1)),'c':np.tile([2.,1.],(500,1))}
        p={'reference':np.zeros(500,int),'safe:0':np.ones(500,int)}
        self.assertEqual(select(p,d,0)[0]['safe'],'reference')
    def test_report_pairing(self):
        d={'q':np.tile([1.,.9],(100,1)),'c':np.tile([2.,1.],(100,1)),'g':np.array([str(i//2) for i in range(100)])}
        r=report(d,np.ones(100,int),0,1)
        self.assertAlmostEqual(r['saving_lcb'],.5)
        self.assertAlmostEqual(r['quality_lcb'],-.1)

def main():
    if '--self-test' in sys.argv:
        if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful(): raise SystemExit(1)
        return
    from datasets import load_dataset
    ds=load_dataset('SinapisAI/RobustRouteBench','text',revision=REV)
    train,models=read_rows(ds['train'])
    test,_=read_rows(ds['test'],models)
    if len(models)!=63 or len(train['q'])!=3000 or len(test['q'])!=6582:
        raise ValueError('unexpected pinned dataset dimensions')
    print(json.dumps(run(train,test,models),indent=2,allow_nan=False))

if __name__=='__main__': main()
