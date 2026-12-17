"""Offline analysis of paired DeepSeek predictions. Python 3.10+, numpy, pandas."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
data = pd.read_csv(root/'aligned.csv', dtype={'id':str, 'group_id':str})
arms = ['minimal_off','minimal_on','v2_off','v2_on']
weights = dict(reasoning_minimal=[-1,1,0,0], reasoning_v2=[0,0,-1,1],
               v2_minus_minimal_off=[-1,0,1,0], v2_minus_minimal_on=[0,-1,0,1],
               interaction=[1,-1,-1,1])
assert data.id.is_unique and (data.shared == data[arms].notna().all(axis=1)).all()
d = data[data.shared==1].copy()
d[arms] = d[arms].astype(int)
assert len(d)==1944 and d.gold.sum()==21

def save(name, rows):
    pd.DataFrame(rows).to_csv(root/(name+'.csv'),index=False,float_format='%.10g')

def macro(cm):
    tn,fp,fn,tp=np.moveaxis(cm,-1,0)
    return tn/np.maximum(1,2*tn+fp+fn) + tp/np.maximum(1,2*tp+fp+fn)

def metric(y,z):
    cm = np.bincount(2*y+z, minlength=4)
    tn,fp,fn,tp = cm
    return dict(n=len(y), flags=tp+fp, tp=tp, fp=fp, fn=fn, tn=tn, macro_f1=macro(cm),
                toxic_f1=2*tp/max(1,2*tp+fp+fn), precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn), accuracy=(tp+tn)/len(y))

def contrasts(x, scope):
    groups,idx = np.unique(x.group_id.to_numpy(), return_inverse=True)
    n=len(groups)
    # One group draw is shared by all four arms. Sort IDs as strings.
    mat=np.stack([np.bincount(4*idx.ravel()+2*x.gold+x[a],minlength=n*4).reshape(n,4)
                  for a in arms],axis=1)
    rng=np.random.default_rng(595)
    draws=[]
    for _ in range(100):
        counts=np.array([np.bincount(row,minlength=n) for row in rng.integers(n,size=(100,n))])
        draws.append(macro((counts@mat.reshape(n,16)).reshape(100,4,4)))
    sim=np.vstack(draws)
    for title,w in weights.items():
        lo,hi=np.quantile(sim@w,[.025,.975])
        yield dict(scope=scope,comparison=title,n=len(x),groups=n,
                   delta_macro_f1=macro(mat.sum(axis=0))@w,ci_low=lo,ci_high=hi)

scores, changes, intervals=[],[],[]
for name,x in [('all',d),('context_flip',d[d.context_flip==1]),('stable',d[d.context_flip==0])]:
    for a in arms:
        scores.append(dict(scope=name,arm=a,**metric(x.gold,x[a]),
            fp_zero_votes=((x[a]==1)&(x.with_context_vote_fraction==0)).sum(),
            successful_usd=x[a+'_cost_usd'].sum(),mean_ms=x[a+'_latency_ms'].mean(),
            mean_reasoning_tokens=x[a+'_reasoning_tokens'].mean()))
    intervals.extend(contrasts(x,name))
    for i,j in [(0,1),(2,3),(0,2),(1,3)]:
        a,b=arms[i],arms[j]
        gain=(x[a]==0)&(x[b]==1)
        loss=(x[a]==1)&(x[b]==0)
        changes.append(dict(scope=name,before=a,after=b,
            tp_gained=(gain&(x.gold==1)).sum(),tp_lost=(loss&(x.gold==1)).sum(),
            fp_added=(gain&(x.gold==0)).sum(),fp_removed=(loss&(x.gold==0)).sum(),
            fp_added_zero_votes=(gain&(x.with_context_vote_fraction==0)).sum()))
save('scores',scores)
save('contrasts',intervals)
save('transitions',changes)
save('positive_cases',d.loc[d.gold==1,['id','context_flip','with_context_vote_fraction']+arms])
save('prediction_patterns',d.groupby(arms+['gold','context_flip']).size().reset_index(name='n'))

# Exhaust all completions of the six missing binary predictions. No imputation in primary tables.
missing=np.argwhere(data[arms].isna().to_numpy())
assert len(missing)==6
bounds=[]
for bits in itertools.product([0,1],repeat=len(missing)):
    p=data[arms].to_numpy(copy=True)
    p[tuple(missing.T)]=bits
    vals=np.array([metric(data.gold,z)['macro_f1'] for z in p.astype(int).T])
    bounds.append(dict(zip(arms,vals))|{'interaction':vals@weights['interaction']})
save('sensitivity',pd.DataFrame(bounds).agg(['min','max']).T.rename_axis('quantity').reset_index())

replays=[]
first=arms[0]
route=d[first]==1
for a in arms[1:]:
    z=d[a].where(route,0)
    cost=d[first+'_cost_usd'].sum()+d.loc[route,a+'_cost_usd'].sum()
    time=d[first+'_latency_ms'].sum()+d.loc[route,a+'_latency_ms'].sum()
    replays.append(dict(first=first,second=a,second_calls=route.sum(),**metric(d.gold,z),
        successful_usd=cost,saving_vs_second_alone=1-cost/d[a+'_cost_usd'].sum(),
        mean_serial_ms=time/len(d)))
save('cascade_replay',replays)
save('review_buckets',d.groupby(['minimal_off','v2_off']).gold.agg(['size','sum','mean']).reset_index()
    .rename(columns={'size':'n','sum':'toxic','mean':'toxic_fraction'}))
