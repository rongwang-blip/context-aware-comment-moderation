"""Offline CCC validation replay. Requires Python 3.10+, numpy and pandas."""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
d=pd.read_csv(root/'paired.csv',dtype={'id':str,'group_id':str}).sort_values('confidence',kind='stable').reset_index(drop=True)
n=len(d)
y=d.gold.to_numpy()
p=d.p_positive.to_numpy()
b=(p>=.50).astype(int)
z=d.zero_shot.to_numpy()
f=d.four_shot.to_numpy()
flip=d.context_flip.to_numpy()==1
assert n==1950 and d.id.is_unique and sum(y)==22 and flip.sum()==101
assert np.allclose(d.confidence,np.maximum(p,1-p),atol=1.01e-6,rtol=0)
assert all(set(a)=={0,1} for a in [b,y,z,f])
rank=np.arange(n)+1
full=rank<=n
def save(file,table):
 pd.DataFrame(table).to_csv(root/(file+'.csv'),index=False,float_format='%.10g')
def macro(cm):
 tn,fp,fn,tp=np.moveaxis(cm,-1,0)
 return tn/np.maximum(1,2*tn+fp+fn)+tp/np.maximum(1,2*tp+fp+fn)
def stats(a,m):
 cm=np.bincount(2*y[m]+a[m],minlength=4)
 tn,fp,fn,tp=cm
 return dict(n=m.sum(),tp=tp,fp=fp,fn=fn,tn=tn,macro_f1=macro(cm),
   precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),toxic_f1=2*tp/max(1,2*tp+fp+fn),
   accuracy=(tp+tn)/m.sum(),bert_misses_recovered=(m&(b==0)&(a==1)&(y==1)).sum(),
   bert_hits_lost=(m&(b==1)&(a==0)&(y==1)).sum(),bert_fp_removed=(m&(b==1)&(a==0)&(y==0)).sum(),
   new_fp_vs_bert=(m&(b==0)&(a==1)&(y==0)).sum())
policies={}; rows=[]; subs=[]
def add(key,pred,arm=None,k=0):
 policies[key]=pred
 mask=rank<=k
 cost=d.loc[mask,arm+'_cost_usd'].sum() if arm else 0
 ms=d.loc[mask,arm+'_latency_ms'].sum()/n if arm else 0
 if k!=n: ms+=d.bert_ms.mean()
 rows.append(dict(policy=key,calls=k,api_usd=cost,serial_ms_per_input=ms,**stats(pred,full)))
 for name,m in [('flip',flip),('stable',~flip)]:
  subs.append(dict(policy=key,scope=name,routed=(m&mask).sum(),**stats(pred,m)))
add('bert',b)
for cutoff in [.65,.9]:add(f'bert_{cutoff}',(p>=cutoff).astype(int))
budgets=[1,2,5,10,20,30]
for arm,a in [('zero_shot',z),('four_shot',f)]:
 add(arm,a,arm,n)
 for pct in budgets:
  k=round(n*pct/100)
  assert d.confidence.iloc[k-1]<d.confidence.iloc[k]
  add(f'{arm}_{pct}pct',np.where(rank<=k,a,b),arm,k)
save('policies',rows)
save('subsets',subs)
cases=d[['id','group_id','gold','vote_fraction','context_flip','confidence','p_positive','zero_shot','four_shot']].copy()
cases['bert']=b;cases['confidence_rank']=rank
cases['four_vs_zero']=np.where(f==z,'same',np.where(f==y,'fixed','broken'))
save('positive_cases',cases[y==1])
save('prompt_changes',cases[f!=z])
save('overlap',cases.groupby(['gold','bert','zero_shot','four_shot']).size().reset_index(name='n'))
# A descriptive, label-informed reference. Find the highest cutoff that retains each number of true positives.
ref=[]
for cutoff in np.unique(p[y==1])[::-1]:
 a=(p>=cutoff).astype(int)
 ref.append(dict(cutoff=cutoff,**stats(a,full)))
save('threshold_frontier',ref)
# Draw the same groups across all fixed policies. No budget or threshold tuning within draws.
groups,ix=np.unique(d.group_id.to_numpy(),return_inverse=True); G=len(groups)
mat=np.stack([np.bincount(ix.ravel()*4+2*y+a,minlength=G*4).reshape(G,4) for a in policies.values()],axis=1)
rng=np.random.default_rng(595)
sims=[]
for _ in range(100):
 counts=np.stack([np.bincount(draw,minlength=G) for draw in rng.integers(G,size=(100,G))])
 sims.append(macro((counts@mat.reshape(G,-1)).reshape(100,-1,4)))
sim=np.vstack(sims);pt=macro(mat.sum(axis=0));ci=[]
for key in policies:
 refs=[] if key=='bert' else ['bert']
 if key.startswith('four_shot'):refs.append(key.replace('four_shot','zero_shot'))
 for ref in refs:
  i=list(policies).index(key);j=list(policies).index(ref)
  lo,hi=np.quantile(sim[:,i]-sim[:,j],[.025,.975])
  ci.append(dict(policy=key,reference=ref,groups=G,delta_macro_f1=pt[i]-pt[j],ci_low=lo,ci_high=hi))
save('contrasts',ci)
