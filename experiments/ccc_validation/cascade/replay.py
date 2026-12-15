"""Run with Python 3.10+, pandas and numpy. No network or API calls."""
from pathlib import Path
import numpy as np, pandas as pd
root=Path(__file__).resolve().parent
d=pd.read_csv(root/'inputs.csv',dtype={'id':str,'group_id':str}).sort_values('confidence',kind='stable').reset_index(drop=True)
n=len(d);p=d.p_positive.to_numpy(); y=d.gold.to_numpy();v=d.v2_off.to_numpy()
assert d.id.is_unique and n==1950 and sum(y)==22 and set(v)=={0,1}
assert np.allclose(d.confidence,np.maximum(p,1-p),rtol=0,atol=1.01e-6)
b=(p>=.5).astype(int); rank=np.arange(n); flip=d.context_flip.to_numpy()==1
def save(f,rows):
 pd.DataFrame(rows).to_csv(root/(f+'.csv'),index=False,float_format='%.10g')
def counts(z,m):
 return np.bincount((2*y+z)[m],minlength=4)
def mf(c):
 tn,fp,fn,tp=np.moveaxis(c,-1,0)
 return tn/np.maximum(1,2*tn+fp+fn)+tp/np.maximum(1,2*tp+fp+fn)
def stats(z,m):
 tn,fp,fn,tp=counts(z,m)
 return dict(n=m.sum(),tp=tp,fp=fp,fn=fn,tn=tn,macro_f1=mf([tn,fp,fn,tp]),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),toxic_f1=2*tp/max(1,2*tp+fp+fn),accuracy=(tp+tn)/m.sum(),fixed=((z==y)&(b!=y)&m).sum(),broken=((z!=y)&(b==y)&m).sum())
allrows=rank<n
models={};rows=[];slices=[]
def add(name,z,r):
 models[name]=z
 rows.append(dict(policy=name,calls=r.sum(),api_usd=d.v2_off_cost_usd[r].sum(),serial_ms_per_input=(0 if name=='deepseek' else d.latency_ms.mean())+d.v2_off_latency_ms[r].sum()/n,**stats(z,allrows)))
 for title,m in [('flip',flip),('stable',~flip)]:
  slices.append(dict(policy=name,subset=title,routed=(m&r).sum(),**stats(z,m)))
for h in range(50,100,5):
 add(f'threshold_{h}',(p>=h/100).astype(int),rank<0)
add('deepseek',v,allrows)
for h in (1,2,5,10,20,30):
 k=round(n*h/100);r=rank<k
 assert d.confidence[k-1]<d.confidence[k]
 add(f'route_{h}',np.where(r,v,b),r)
save('policies',rows);save('subsets',slices)
bands=[]
for lo,hi in zip([0,2,5,10,20,30],[2,5,10,20,30,100]):
 l,u=round(n*lo/100),round(n*hi/100)
 m=(rank>=l)&(rank<u)
 bands.append(dict(low_pct=lo,high_pct=hi,confidence_min=d.confidence[l],confidence_max=d.confidence[u-1],classifier_errors=((b!=y)&m).sum(),**stats(v,m)))
save('confidence_bands',bands)
cases=d[['id','group_id','gold','context_flip','p_positive','confidence','v2_off']].copy()
cases['rank']=rank+1;cases['bert']=b;cases['route_5']=models['route_5'];cases['threshold_65']=models['threshold_65']
cases['effect']=np.where(b==v,'same',np.where(v==y,'fixed','broken'))
save('case_audit',cases[(b!=y)|(b!=v)|(y==1)|(models['threshold_65']!=b)])
# Conditional intervals for fixed decisions. Resample groups jointly across policies.
g,ix=np.unique(d.group_id.to_numpy(),return_inverse=True)
G=len(g);ix=ix.ravel()
mat=np.stack([np.bincount(4*ix+2*y+z,minlength=G*4).reshape(G,4) for z in models.values()],axis=1)
rng=np.random.default_rng(595);sims=[]
for _ in range(100):
 freq=np.array([np.bincount(a,minlength=G) for a in rng.integers(G,size=(100,G))])
 sims.append(mf((freq@mat.reshape(G,-1)).reshape(100,-1,4)))
sim=np.vstack(sims);points=mf(mat.sum(axis=0));ci=[]
for ref in ['threshold_50','route_5']:
 j=list(models).index(ref)
 for i,key in enumerate(models):
  if i==j:continue
  low,high=np.quantile(sim[:,i]-sim[:,j],[.025,.975])
  ci.append(dict(policy=key,reference=ref,delta=points[i]-points[j],low=low,high=high))
save('paired_intervals',ci)
