"""LUM-014D: paired two-node inference and external wall-power log analysis."""
import argparse
import bisect
import csv
import json
import math
import random
import statistics
import time
from pathlib import Path
from lumen.distributed_cache_benchmark import (
    PORTS, MODEL_SHA, MODES, Router, workload, correct, erase, infer, preflight
)
from lumen.token_benchmark import save

PAIRS=4
REPEATS=3
ENERGY_GATE=.15

def collect(a):
    out=Path(a.out).resolve()
    if out.exists():
        raise FileExistsError('Choose a fresh report filename')
    tasks=workload()
    report={'experiment':'LUM-014D','status':'RUNNING',
            'topology':'operator-declared-two-physical-hosts',
            'model_sha256_expected':MODEL_SHA,'pairs':PAIRS,
            'repeats_per_phase':REPEATS,'phases':[]}
    save(out,report)
    try:
        preflight()
        for i in range(PAIRS):
            sequence=tasks*REPEATS
            random.Random(140400+i).shuffle(sequence)
            for mode in (MODES if i%2==0 else MODES[::-1]):
                phase={'pair':i,'mode':mode,'rows':[]}
                report['phases'].append(phase)
                phase['start_utc_s']=time.time()
                start=time.perf_counter()
                phase['erased']=[erase(p) for p in PORTS]
                router=Router(mode)
                used=set()
                for j,task in enumerate(sequence):
                    node=router.choose(task['group'])
                    row=infer(PORTS[node],task['prompt'])
                    if node not in used and row['prompt_reused']!=0:
                        raise ValueError('Unexpected reuse after phase reset')
                    used.add(node)
                    router.record(node,task['group'])
                    phase['rows'].append({'position':j,'id':task['id'],'node':node,
                        'correct':correct(row['content'],task['expected']),**row})
                phase['end_utc_s']=time.time()
                phase['elapsed_s']=time.perf_counter()-start
                if abs(phase['end_utc_s']-phase['start_utc_s']-phase['elapsed_s'])>.25:
                    raise ValueError('Clock changed during measured phase')
                save(out,report)
        report['status']='COMPLETE'
    except (Exception,KeyboardInterrupt) as exc:
        report['status']='FAILED'
        report['error_type']=type(exc).__name__
        save(out,report)
        raise
    save(out,report)
    print('Inference complete; analyze with two external power logs.')

def read_power(path):
    with open(path,newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not {'utc_epoch_s','watts'}<=set(reader.fieldnames or []):
            raise ValueError('CSV requires utc_epoch_s,watts')
        rows=[(float(r['utc_epoch_s']),float(r['watts'])) for r in reader]
    if len(rows)<2 or any(not math.isfinite(t) or not math.isfinite(w) or w<0 for t,w in rows):
        raise ValueError('Invalid real-power samples')
    if any(b[0]<=a[0] for a,b in zip(rows,rows[1:])):
        raise ValueError('Timestamps must strictly increase')
    return rows

def integrate(rows,start,end,max_gap):
    """Trapezoid estimate in joules, requiring bracketing samples."""
    if not start<end or max_gap<=0:
        raise ValueError('Invalid phase or sample gap')
    times=[x[0] for x in rows]
    if start<times[0] or end>times[-1]:
        raise ValueError('Power log does not bracket phase')
    lo=max(0,bisect.bisect_right(times,start)-1)
    hi=bisect.bisect_left(times,end)
    energy=0.
    for (t0,w0),(t1,w1) in zip(rows[lo:hi],rows[lo+1:hi+1]):
        gap=t1-t0
        if gap>max_gap:
            raise ValueError('Sample gap exceeds declared limit')
        a,b=max(start,t0),min(end,t1)
        if b>a:
            wa=w0+(w1-w0)*(a-t0)/gap
            wb=w0+(w1-w0)*(b-t0)/gap
            energy+=(wa+wb)*(b-a)/2
    if energy<=0 or not math.isfinite(energy):
        raise ValueError('Nonpositive integrated energy')
    return energy

def analyze(report,meters,accuracy,max_gap,clock_error,power_caps):
    if report.get('status')!='COMPLETE' or report.get('experiment')!='LUM-014D':
        raise ValueError('Complete LUM-014D report required')
    if not 0<=accuracy<1 or not 0<=clock_error<math.inf:
        raise ValueError('Invalid instrument uncertainty')
    if not all(math.isfinite(x) and x>0 for x in power_caps):
        raise ValueError('Invalid declared power bounds')
    if any(w>cap for rows,cap in zip(meters,power_caps) for _,w in rows):
        raise ValueError('Observed sample exceeds declared power bound')
    phases=report['phases']
    by={(p['pair'],p['mode']):p for p in phases}
    expected={(i,m) for i in range(PAIRS) for m in MODES}
    if set(by)!=expected or len(phases)!=len(by):
        raise ValueError('Incomplete paired phases')
    def stats(p):
        start,end=p['start_utc_s'],p['end_utc_s']
        if abs(end-start-p['elapsed_s'])>.25:
            raise ValueError('Inconsistent clocks')
        energy=[integrate(rows,start,end,max_gap) for rows in meters]
        total=sum(energy)
        # Instrument and timestamp error sensitivity only; sampling/integration
        # error is not guaranteed bounded by this expression.
        error=accuracy*total+2*clock_error*sum(power_caps)
        rows=p['rows']
        if len(rows)!=len(workload())*REPEATS:
            raise ValueError('Incomplete workload')
        return dict(joules=total,per_host_joules=energy,
            sensitivity_joules=error,correct=sum(r['correct'] is True for r in rows),
            requests=len(rows),elapsed_s=p['elapsed_s'],
            processed_tokens=sum(r['prompt_processed'] for r in rows),
            reused_tokens=sum(r['prompt_reused'] for r in rows),
            joules_per_correct=total/sum(r['correct'] is True for r in rows)
                if any(r['correct'] is True for r in rows) else None)
    pairs=[]
    for i in range(PAIRS):
        a,b=by[i,'round_robin'],by[i,'cache_aware']
        if [(r['position'],r['id']) for r in a['rows']]!=[(r['position'],r['id']) for r in b['rows']]:
            raise ValueError('Unmatched requests')
        x,y=stats(a),stats(b)
        exact=all(all(r[k]==s[k] for k in ('tokens','content','stop_type'))
                  for r,s in zip(a['rows'],b['rows']))
        lower=x['joules']-x['sensitivity_joules']
        conservative=1-(y['joules']+y['sensitivity_joules'])/lower if lower>0 else None
        pairs.append(dict(pair=i,baseline=x,cache_aware=y,exact_match=exact,
            quality_gate=x['correct']==y['correct']==x['requests'] and exact,
            gross_saving=1-y['joules']/x['joules'],
            instrument_sensitivity_saving=conservative))
    gate=all(p['quality_gate'] and p['instrument_sensitivity_saving'] is not None
        and p['instrument_sensitivity_saving']>=ENERGY_GATE
        and p['cache_aware']['processed_tokens']<p['baseline']['processed_tokens']
        for p in pairs)
    return dict(pairs=pairs,median_gross_saving=statistics.median(p['gross_saving'] for p in pairs),
        pilot_gate=gate,scope='operator-attested wall-power logs; trapezoid estimate; instrument and clock sensitivity is not a statistical confidence bound; sampling and systematic errors remain',
        physical_host_identity_verified=False,external_instrument_verified=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest='action',required=True)
    c=sp.add_parser('collect')
    c.add_argument('--out',required=True)
    c.add_argument('--dedicated-nodes',action='store_true',required=True)
    c.add_argument('--two-physical-hosts',action='store_true',required=True)
    a=sp.add_parser('analyze')
    for x in ('report','meter1','meter2','out'): a.add_argument('--'+x,required=True)
    a.add_argument('--relative-accuracy',type=float,required=True,help='Fraction, not percent')
    a.add_argument('--max-gap-s',type=float,required=True)
    a.add_argument('--clock-error-s',type=float,required=True)
    a.add_argument('--power-cap-w',type=float,nargs=2,required=True)
    args=p.parse_args()
    if args.action=='collect':
        collect(args)
    else:
        out=Path(args.out).resolve()
        if out.exists(): raise FileExistsError('Choose a fresh analysis filename')
        report=json.loads(Path(args.report).read_text(encoding='utf-8'))
        result=analyze(report,[read_power(args.meter1),read_power(args.meter2)],
            args.relative_accuracy,args.max_gap_s,args.clock_error_s,args.power_cap_w)
        save(out,result)
        print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__': main()
