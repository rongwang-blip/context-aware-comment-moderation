"""Run python reproduce.py with NumPy. No network calls."""
import csv
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
data=list(csv.DictReader((ROOT/'aligned.csv').open(encoding='utf-8-sig')))
assert len({r['id'] for r in data})==len(data)==1950
models=['qwen_off','qwen_on','deepseek_on','astra_low']
def export(name,rows):
    with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def safe(n,d):
    return n/d if d else 0.
def point(rows,m):
    y=[int(r['gold']) for r in rows]
    p=[int(r[m+'_label']) for r in rows]
    tn,fp,fn,tp=map(int,np.bincount(np.array(y)*2+p,minlength=4))
    fpos=safe(2*tp,2*tp+fp+fn)
    fneg=safe(2*tn,2*tn+fp+fn)
    return dict(n=len(rows),gold_positive=sum(y),tp=tp,fp=fp,fn=fn,tn=tn,
                macro_f1=(fpos+fneg)/2,f1_toxic=fpos,f1_nontoxic=fneg,accuracy=(tp+tn)/len(y),
                precision=safe(tp,tp+fp),recall=safe(tp,tp+fn))
def bootstrap(rows,arms):
    # Same sampled thread groups for every arm within a comparison.
    groups,inv=np.unique([r['group_id'] for r in rows],return_inverse=True)
    y=np.array([int(r['gold']) for r in rows])
    mats=[]
    for m in arms:
        code=2*y+np.array([int(r[m+'_label']) for r in rows])
        mats.append(np.bincount(4*inv+code,minlength=4*len(groups)).reshape(-1,4))
    counts=np.hstack(mats)
    rng=np.random.default_rng(595)
    batches=[]
    for _ in range(100):
        draw=rng.integers(0,len(groups),(100,len(groups)))
        weights=np.array([np.bincount(b,minlength=len(groups)) for b in draw])
        tn,fp,fn,tp=(weights@counts).reshape(100,len(arms),4).transpose(2,0,1)
        batches.append(tn/np.maximum(1,2*tn+fp+fn)+tp/np.maximum(1,2*tp+fp+fn))
    return dict(zip(arms,np.vstack(batches).T))
def resource(rows,m):
    def a(col):
        return np.array([float(r[m+'_'+col]) for r in rows if r[m+'_'+col]!=''])
    lat=a('latency_ms')
    reason=a('reasoning_tokens')
    usd=a('cost_usd')
    return dict(model=m,n=len(rows),coverage=len(rows)/1950,mean_ms=lat.mean(),median_ms=np.median(lat),
                p95_ms=np.quantile(lat,.95),input_sum=int(a('prompt_tokens').sum()),output_sum=int(a('completion_tokens').sum()),
                mean_reasoning=reason.mean() if len(reason) else '',reasoning_gt_zero=int((reason>0).sum()) if len(reason) else '',
                saved_cost_usd=usd.sum() if len(usd)==len(rows) else '',
                cost_source='OpenRouter usage' if m in ('deepseek_on','qwen_on') else 'Standard estimate' if m=='astra_low' else 'unavailable')
available={m:[r for r in data if r[m+'_label']!=''] for m in models}
common=[r for r in data if all(r[m+'_label']!='' for m in models)]
qpair=[r for r in data if all(r[m+'_label']!='' for m in models[:2])]
assert len(common)==1939 and len(qpair)==1941
subsets={'all_available':None,'available_flip':None,'common':common,
         'common_flip':[r for r in common if r['context_flip']=='1'],
         'common_stable':[r for r in common if r['context_flip']=='0'],'qwen_pair':qpair}
scores=[]
contrasts=[]
for scope,rows in subsets.items():
    arms=models[:2] if scope=='qwen_pair' else models
    boot=bootstrap(rows,arms) if scope in ('common','qwen_pair') else None
    for m in arms:
        sub=rows if rows is not None else available[m]
        if scope=='available_flip':sub=[r for r in sub if r['context_flip']=='1']
        lo,hi=np.quantile(boot[m],[.025,.975]) if boot else ('','')
        scores.append(dict(scope=scope,model=m,**point(sub,m),macro_ci_low=lo,macro_ci_high=hi))
    if boot:
        for m in arms[1:]:
            lo,hi=np.quantile(boot[m]-boot[arms[0]],[.025,.975])
            contrasts.append(dict(scope=scope,model=m,reference=arms[0],delta_macro_f1=point(rows,m)['macro_f1']-point(rows,arms[0])['macro_f1'],low=lo,high=hi))
export('metrics.csv',scores)
export('paired_deltas.csv',contrasts)
export('resources.csv',[resource(available[m],m) for m in models])
changes=[dict(id=r['id'],gold=r['gold'],context_flip=r['context_flip'],off=r['qwen_off_label'],on=r['qwen_on_label'],
              change='fixed' if r['qwen_on_label']==r['gold'] else 'introduced') for r in qpair if r['qwen_on_label']!=r['qwen_off_label']]
export('qwen_changes.csv',changes)
print('Recomputed',len(scores),'scores and',len(contrasts),'paired contrasts.')
