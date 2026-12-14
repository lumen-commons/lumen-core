"""Exploratory pre-inference routing on real digits; CPU time, not energy."""
import json
from time import process_time_ns
import numpy as np
from scipy.stats import beta
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TARGET=.95
ALPHA=.05
QUANTILES=(0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)


def lower(k,n,alpha):
    return float(beta.ppf(alpha,k,n-k+1)) if k else 0.


def run():
    X,y=load_digits(return_X_y=True)
    train,rest=train_test_split(np.arange(len(y)),test_size=.5,random_state=1603,stratify=y)
    gate,rest=train_test_split(rest,train_size=.3,random_state=1604,stratify=y[rest])
    cal,test=train_test_split(rest,test_size=4/7,random_state=1605,stratify=y[rest])
    small=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500,random_state=16)).fit(X[train],y[train])
    large=make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')).fit(X[train],y[train])
    # Fold scaling into linear weights. Identical fast small inference for all policies.
    scaler,model=small.steps[0][1],small.steps[1][1]
    w=model.coef_/scaler.scale_; b=model.intercept_-w@scaler.mean_
    def s(x): return int(model.classes_[np.argmax(w@x+b)])
    def l(x): return int(large.predict(x.reshape(1,-1))[0])
    assert np.array_equal([s(x) for x in X],small.predict(X))
    sp=np.array([s(x) for x in X]); lp=large.predict(X)
    # Learn incremental correctness, not small-model confidence, on a separate split.
    delta=(lp[gate]==y[gate]).astype(float)-(sp[gate]==y[gate]).astype(float)
    ridge=Ridge(alpha=100.).fit(X[gate]/16.,delta)
    gw=ridge.coef_/16.; gb=float(ridge.intercept_)
    def score(x): return float(gw@x+gb)
    def ink(x): return float(np.sum(x))
    # Candidate cutoffs depend only on gate-training features, not calibration labels.
    candidates={'small':('none',float('inf')),'large':('all',float('-inf'))}
    for name,fn in [('learned',score),('ink',ink)]:
        vals=np.array([fn(x) for x in X[gate]])
        for i,q in enumerate(QUANTILES): candidates[f'{name}_{i}']=(name,float(np.quantile(vals,q)))
    def route(x,p):
        name,t=p
        if name=='none': return s(x),0
        if name=='all': return l(x),1
        use=(score(x) if name=='learned' else ink(x))>=t
        return (l(x),1) if use else (s(x),0)
    def evaluate(indices,policies,reps,seed):
        rng=np.random.default_rng(seed); names=list(policies); out={n:[0,0,0] for n in names}
        for p in policies.values(): route(X[indices[0]],p)
        for rep in range(reps):
            for i in rng.permutation(indices):
                x=X[i]
                for name in rng.permutation(names):
                    t=process_time_ns(); pred,esc=route(x,policies[name]); elapsed=process_time_ns()-t
                    a=out[name]; a[0]+=int(pred==y[i]); a[1]+=esc; a[2]+=elapsed
        return {name:{'correct':a[0]//reps,'n':len(indices),'accuracy':a[0]/(reps*len(indices)), 'escalation':a[1]/(reps*len(indices)), 'cpu_us_per_correct':a[2]/1000/a[0] if a[0] else None} for name,a in out.items()}
    calibration=evaluate(cal,candidates,2,1606)
    for v in calibration.values(): v['lower_simultaneous']=lower(v['correct'],v['n'],ALPHA/len(candidates))
    def choose(prefix):
        eligible=[n for n in candidates if (n.startswith(prefix) or n in ('small','large')) and calibration[n]['lower_simultaneous']>=TARGET]
        return min(eligible,key=lambda n:calibration[n]['cpu_us_per_correct']) if eligible else None
    learned=choose('learned_'); heuristic=choose('ink_')
    # A missing eligible policy is an abstention from deployment, not a safety guarantee.
    policies={n:candidates[n] for n in ('small','large')}
    for name,key in [('learned_selected',learned),('heuristic_selected',heuristic)]:
        if key is not None: policies[name]=candidates[key]
    results=evaluate(test,policies,7,1607)
    for v in results.values(): v['lower_95_unadjusted']=lower(v['correct'],v['n'],ALPHA)
    return {'splits':list(map(len,(train,gate,cal,test))),'target':TARGET,'selected':{'learned':learned,'heuristic':heuristic},'calibration':calibration,'holdout':results,'scope':'exploratory reused dataset; process CPU time, not joules'}

if __name__=='__main__': print(json.dumps(run(),indent=2))
