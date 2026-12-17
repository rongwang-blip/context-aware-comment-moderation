"""Recompute the CCC H3 validation tables offline from the original local exports.

Usage: python replay.py CCC_H3_Dual_Results.zip path/to/CCC.windows.zip/data --out replay
Requires Python 3.10+, NumPy and pandas. No API calls or row-level outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ARMS = ['ds-off', 'ds-on', 'qwen-off', 'qwen-on', 'astra-low', 'astra-medium']
CUTS = ['bert_0.50', 'bert_0.87']
DRAWS = 50000
SEED = 595
BANDS = [(30,70), (35,65), (40,60), (40,70), (45,65), (85,95), (87,94), (87,95), (46,87)]
H3_HASH = '4abe0b34da9a58da7011270dab4c97b1f42f40b2ef1ff34c4e35020733b5bda1'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def f1(tp, fp, pos, neg):
    """Binary Macro-F1 with both classes retained and zero for undefined F1."""
    tn = neg - fp
    return (tp / np.maximum(1, pos + tp + fp)
            + tn / np.maximum(1, 2*tn + fp + pos - tp))


def stats(y, z):
    require(len(y) and np.isin(z, [0,1]).all(), 'Invalid prediction in scoring set')
    p = int(y.sum())
    tp = int((z*y).sum())
    fp = int(z.sum()) - tp
    n = len(y)
    return dict(n=n, gold_toxic=p, tp=tp, fp=fp, fn=p-tp, tn=n-p-fp,
                macro_f1=f1(tp, fp, p, n-p), toxic_f1=2*tp / max(1, tp+p+fp),
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/p if p else None,
                fpr=fp/(n-p) if n>p else None)


def cluster_ci(g, y, a, b):
    """Jointly resample conversation groups using compressed sufficient statistics."""
    _, ix = np.unique(g, return_inverse=True)
    k = ix.max()+1
    # Each row is the pair of confusion matrices for one group, including repeats.
    mat = np.column_stack([np.bincount(ix*4 + 2*y + z, minlength=k*4).reshape(k,4)
                           for z in (a,b)])
    kinds, count = np.unique(mat, axis=0, return_counts=True)
    draws = np.random.default_rng(SEED).multinomial(k, count/k, size=DRAWS) @ kinds
    tn, fp, fn, tp = draws.reshape(-1,2,4).T
    fa, fb = f1(tp, fp, tp+fn, tn+fp)
    return np.quantile([fa, fb, fa-fb], [.025,.975], axis=1).T.flatten()


def load_inputs(source, data, out):
    with ZipFile(source) as z:
        require(z.testzip() is None, 'CRC error')
        def table(key):
            return pd.read_csv(z.open(key+'.csv'))
        calls, cov, metrics, holds = map(table, ['by_id','coverage','metrics','deferred'])
        policy = z.read('H3.txt')
        require(hashlib.sha256(policy).hexdigest()==H3_HASH, 'Wrong H3 instructions')
        (out/'H3.txt').write_bytes(policy)
        settings = json.loads(z.read('openrouter_settings.json'))
        # Export only decoding metadata. Never copy request payloads or credentials.
        rows = []
        for name in ARMS[:4]:
            s = settings[name]
            rows.append(dict(method=name,model=s['model'],provider=s['provider']['only'][0],
                             temperature=s.get('temperature'),max_tokens=s['max_tokens'],
                             reasoning_enabled=s['reasoning']['enabled'],logprobs=s.get('logprobs',False),
                             top_logprobs=s.get('top_logprobs')))
        save(out,'settings',rows)
    require(calls.id.is_unique and len(calls)==1950, 'Unexpected reply IDs')
    info = pd.read_csv(data/'score_only.csv').set_index('id',verify_integrity=True)
    history = pd.read_csv(data/'historical.csv').set_index('id',verify_integrity=True)
    require(set(calls.id)==set(info.index)==set(history.index), 'Different validation IDs')
    d = calls.set_index('id').loc[info.index]
    for col in ['group','gold','bert']:
        require(np.array_equal(d[col],info[col]), 'Mismatched '+col)
    require(d.gold.isin([0,1]).all() and d.gold.sum()==22 and d.group.nunique()==1938,
            'Wrong validation labels or groups')
    require(set(cov.method)==set(ARMS) and len(cov)==6, 'Unexpected coverage')
    require(not holds.duplicated(['profile','id']).any(), 'Duplicate held items')
    for c in cov.itertuples():
        v = d[c.method]
        h = holds.loc[holds.profile==c.method,'id']
        require(v.dropna().isin([0,1]).all() and v.loc[h].isna().all(), 'Unexpected label')
        require(c.unsent_or_pending==0 and c.recorded+c.deferred==len(d)
                and len(h)==c.deferred and c.recorded==c.valid+c.excluded
                and v.count()==c.valid and v.isna().sum()==c.missing_total, 'Coverage mismatch')
    cov['missing_gold_toxic'] = [int(d.gold[d[n].isna()].sum()) for n in cov.method]
    save(out,'coverage',cov)
    save(out,'hold_summary',holds.groupby(['profile','reason']).size().reset_index(name='count'))
    return d.join(info[['flip','s']]).join(history), metrics


def save(out, name, rows):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.9g',lineterminator='\n')


def analyze(d, original, out, windows):
    p = d.bert.to_numpy()
    y = d.gold.to_numpy(dtype=int)
    g = d.group.to_numpy()
    sensitivity = d.s.to_numpy()
    flip = d.flip.to_numpy(bool)
    ok = np.ones(len(d),bool)
    pred = {n:d[n].fillna(-1).to_numpy(int) for n in ARMS}
    base = {n:(p>=float(n[-4:])).astype(int) for n in CUTS}
    b = base[CUTS[0]]
    all_six = (d[ARMS].notna().all(axis=1)).to_numpy()
    masks = {'validation':ok, 'common_six':all_six,
             'paired_deepseek':(pred['ds-off']>=0)&(pred['ds-on']>=0),
             'paired_qwen':(pred['qwen-off']>=0)&(pred['qwen-on']>=0)}
    for n,z in pred.items():
        masks[n+('/all1950' if min(z)>=0 else '/valid_only')] = z>=0
    for row in original.to_dict('records'):
        m = masks[row['scope']]
        values = stats(y[m],{**base,**pred}[row['method']][m])
        for key,v in values.items():
            require(abs(row[key]-v)<=5.1e-9, 'Source metric mismatch '+str((row['scope'],key)))
    require(len(original)==36 and all_six.sum()==1898 and y[all_six].sum()==18, 'Unexpected report')
    print('Verified all 36 source metric rows. Six-arm comparison:', all_six.sum(), 'replies.')
    verified=[]
    for row in original.to_dict('records'):
        m=masks[row['scope']]
        z={**base,**pred}[row['method']]
        verified.append(dict(scope=row['scope'],method=row['method'],**stats(y[m],z[m])))
    save(out,'standalone',verified)
    comparisons = []

    def pair(scope, an, a, bn, b0, mask=ok):
        left, right, gt = a[mask], b0[mask], y[mask]
        la, lb = stats(gt,left), stats(gt,right)
        al, ah, bl, bh, lo, hi = cluster_ci(g[mask],gt,left,right)
        item = dict(scope=scope,left=an,right=bn,n=len(gt),groups=len(np.unique(g[mask])),
                    positives=int(gt.sum()),left_f1=la['macro_f1'],left_lo=al,left_hi=ah,
                    right_f1=lb['macro_f1'],right_lo=bl,right_hi=bh,
                    delta=la['macro_f1']-lb['macro_f1'],lo95=lo,hi95=hi,
                    fixed=int(((left==gt)&(right!=gt)).sum()),
                    broken=int(((left!=gt)&(right==gt)).sum()))
        for prefix,res in [('left',la), ('right',lb)]:
            item.update({prefix+'_'+k:res[k] for k in ['tp','fp','fn','tn','precision','recall']})
        comparisons.append(item)
        return item

    for n,z in pred.items():
        for bn,bz in base.items():
            pair('common_six',n,z,bn,bz,all_six)
            pair('available',n,z,bn,bz,z>=0)
        for label,m in [('flip',flip),('stable',~flip)]:
            for bn,bz in base.items():
                pair(label,n,z,bn,bz,m&(z>=0))
        if n+'_V2' in d:
            old=d[n+'_V2'].fillna(-1).to_numpy(int)
            pair('historical',n,z,n+'_V2',old,(z>=0)&(old>=0))
    for ai,bi in [(1,0),(3,2),(5,4)]:
        n,m = ARMS[ai], ARMS[bi]
        pair('effort',n,pred[n],m,pred[m],(pred[n]>=0)&(pred[m]>=0))
        pair('effort_common',n,pred[n],m,pred[m],all_six)
    pair('classifier_cutoff',CUTS[1],base[CUTS[1]],CUTS[0],b)
    missing = []
    for n,z in pred.items():
        best = np.where(z>=0,z,y)
        worst = np.where(z>=0,z,1-y)
        missing.append(dict(method=n,unavailable=int((z<0).sum()),positive_missing=int(y[z<0].sum()),
                            worst_possible=stats(y,worst)['macro_f1'],best_possible=stats(y,best)['macro_f1'],
                            bert50_fallback=stats(y,np.where(z>=0,z,b))['macro_f1']))
    save(out,'missing_bounds', missing)
    save(out,'omitted', [dict(method=n,**stats(y[~all_six],z[~all_six])) for n,z in
                         {**base,**{k:v for k,v in pred.items() if min(v)>=0}}.items()])
    recover = []
    for bn,bz in base.items():
        misses=(y==1)&(bz==0)
        for name,z in list(pred.items())+[('any_available',np.max(list(pred.values()),axis=0))]:
            recover.append(dict(reference=bn,method=name,missed=int(misses.sum()),
                                recovered=int((z[misses]==1).sum()),missing=int((z[misses]<0).sum())))
    save(out,'rescue',recover)

    def review(ref,z,route,veto=False):
        use=route&(z>=0)
        if veto: use &= ref==1
        return np.where(use,z,ref)

    def changes(ref,z,route,updated):
        fixed=(ref!=y)&(updated==y)
        broken=(ref==y)&(updated!=y)
        return dict(slots=int(route.sum()),unavailable=int((route&(z<0)).sum()),
                    errors_sent=int(((ref!=y)&route).sum()),flip_errors_sent=int(((ref!=y)&route&flip).sum()),
                    fixed=int(fixed.sum()),broken=int(broken.sum()),flip_fixed=int((fixed&flip).sum()),
                    flip_broken=int((broken&flip).sum()), **stats(y,updated))

    rank=1-np.maximum(p,1-p)
    routing=[]
    for pct in [2,5,10]:
        slots=round(len(d)*pct/100)
        for mode in ['replace','veto']:
            for n,z in pred.items():
                for w in [0.,1.5,2.]:
                    route=np.zeros_like(ok)
                    route[np.argsort(-(rank+w*sensitivity),kind='stable')[:slots]]=True
                    new=review(b,z,route,mode=='veto')
                    r=dict(budget_pct=pct,rule=mode,reviewer=n,weight=w,**changes(b,z,route,new))
                    if w==0: conf=new
                    if pct==5 and w:
                        comp=pair('routing5_'+mode,n+' weight '+str(w),new,n+' confidence',conf)
                        r.update({k:comp[k] for k in ['delta','lo95','hi95']})
                    routing.append(r)
    save(out,'routing',routing)
    # Paired retrieval rates conditional on observed error groups and frozen rankings.
    capture=[]
    masks=[('all_errors',b!=y),('flip_errors',(b!=y)&flip)]
    for pct in [2,5,10]:
        slots=round(len(d)*pct/100)
        for w in [0.,1.5,2.]:
            route=np.zeros_like(ok)
            route[np.argsort(-(rank+w*sensitivity),kind='stable')[:slots]]=True
            if w==0:
                reference=route
                continue
            for label,subset in masks:
                groups,ix=np.unique(g[subset],return_inverse=True)
                a=route[subset].astype(int)
                c=reference[subset].astype(int)
                rows=np.column_stack([np.bincount(ix,weights=v) for v in (a-c,np.ones(len(a)))])
                kinds,counts=np.unique(rows,axis=0,return_counts=True)
                draws=np.random.default_rng(SEED).multinomial(len(groups),counts/len(groups),DRAWS)@kinds
                lo,hi=np.quantile(draws[:,0]/draws[:,1],[.025,.975])
                capture.append(dict(budget_pct=pct,slots=slots,weight=w,subset=label,
                                    total=len(a),confidence=c.sum(),combined=a.sum(),
                                    delta=np.mean(a-c),lo95=lo,hi95=hi))
    save(out,'capture',capture)

    # Exact threshold frontier. A tie in the score cannot be split by a deterministic cutoff.
    cutoffs=np.r_[1.,np.unique(p)[::-1]]
    order=np.argsort(-p,kind='stable')
    k=np.searchsorted(-p[order],-cutoffs,side='right')
    t=np.r_[0,np.cumsum(y[order])][k]
    frontier={}
    for hits in np.unique(t):
        j=np.flatnonzero(t==hits)[0]
        frontier[int(hits)]=dict(cutoff=cutoffs[j],**stats(y,(p>=cutoffs[j]).astype(int)))
    save(out,'threshold_frontier',list(frontier.values()))

    bands=[]
    for l,h in BANDS:
        r=(p>=l/100)&(p<h/100)
        for bn,bz in base.items():
            for n,z in pred.items():
                good=r&(z>=0)
                new=review(bz,z,r)
                ctrl=(p>=h/100).astype(int)
                local=stats(y[good],z[good])
                sub=stats(y[good],bz[good])
                hg=changes(bz,z,r,new)
                tag=f'{l:02}-{h:02}'
                pairrow=pair('band_'+tag,n+' + '+bn,new,bn,bz)
                if bn==CUTS[0] and l<=50<h:
                    pair('upper_control_'+tag,n+' + '+bn,new,'cut_'+str(h/100),ctrl)
                row=dict(band=tag,lower=l/100,upper=h/100,base=bn,reviewer=n,
                         routed_toxic=int(y[r].sum()),valid_local=local['n'],local_positive=local['gold_toxic'],
                         local_base=sub['macro_f1'],local_llm=local['macro_f1'],
                         local_tp=local['tp'],local_fp=local['fp'],base_local_tp=sub['tp'],base_local_fp=sub['fp'],
                         upper_only_global=stats(y,ctrl)['macro_f1'],
                         min_fp_at_same_tp=frontier.get(hg['tp'],{}).get('fp'),**hg)
                row.update({k:pairrow[k] for k in ['delta','lo95','hi95']})
                bands.append(row)
    save(out,'bands',bands)
    if windows:
        with ZipFile(windows) as prior:
            win=pd.read_csv(prior.open('pairs_3windows.csv')).set_index('id',verify_integrity=True)
        target=(p>=.85)&(p<.95)
        require(set(d.index[target])==set(win.index) and len(win)==16, 'Wrong window experiment')
        win=win.loc[d.index[target]]
        require(np.array_equal(win.gold,y[target]) and np.array_equal(win.group_id,g[target]),
                'Context experiment does not match')
        systems={}
        window_rows=[]
        for n in ('comment','tail32','parent'):
            z=base[CUTS[1]].copy()
            z[target]=win[n+'_label'].to_numpy()
            systems[n]=z
            arm=stats(y[target],z[target])
            row=pair('minimal16',n,z,CUTS[1],base[CUTS[1]])
            window_rows.append(dict(condition=n,slots=len(win),local_macro=arm['macro_f1'],
                                    mean_prompt_tokens=win[n+'_prompt_tokens'].mean(),
                                    mean_completion_tokens=win[n+'_completion_tokens'].mean(),
                                    **stats(y,z),**{k:row[k] for k in ['delta','lo95','hi95']}))
        for a,c in [('parent','comment'),('tail32','comment'),('tail32','parent')]:
            pair('minimal16',a,systems[a],c,systems[c])
        save(out,'context_minimal16',window_rows)
    save(out,'paired',comparisons)
    search(p,y,g,np.array(list(pred.values())),out)


def search(p,y,g,z,out):
    """Optimize full-system F1 on training rows, including the no-review option."""
    lo,hi=np.triu_indices(101,20)
    bins=np.searchsorted(np.arange(1,100)/100,p,side='right')
    require(len(lo)==3321 and p.max()<1,'Unexpected grid')
    all_ids=np.ones(len(p),bool)
    def sums(a):
        pre=np.zeros((len(a),101),dtype=int)
        for i,row in enumerate(a):
            pre[i,1:]=np.bincount(bins,weights=row,minlength=100).cumsum()
        return pre[:,hi]-pre[:,lo]

    def grid(train,cut):
        b=(p>=cut).astype(int)
        npos=y[train].sum()
        nneg=train.sum()-npos
        change=np.where(z>=0,z-b,0)*train
        tp=sums(change*y)+np.sum(b*y*train)
        fp=sums(change*(1-y))+np.sum(b*(1-y)*train)
        size=sums(train[None,:])[0]
        return f1(tp,fp,npos,nneg),size,b

    def choose(values,size,width):
        eligible=(hi-lo>=width)&(size>0)
        best=np.max(values[:,eligible])
        a,j=np.where((values==best)&eligible[None,:])
        q=size[j].argmin()
        return a[q],j[q],best

    def selection(i,j):
        return dict(reviewer=ARMS[i],lower=lo[j]/100,upper=hi[j]/100)

    scan=[]
    for cut in [.50,.87]:
        vals,count,b=grid(all_ids,cut)
        start=stats(y,b)['macro_f1']
        for width in [20,30]:
            for i,n in enumerate(ARMS):
                _,j,v=choose(vals[[i]],count,width)
                m=(p>=lo[j]/100)&(p<hi[j]/100)
                q=z[i]
                new=np.where(m&(q>=0),q,b)
                sc=stats(y,new)
                require(abs(v-sc['macro_f1'])<1e-12,'Search/replay mismatch')
                valid=m&(q>=0)
                scan.append(dict(base=cut,min_width=width/100,**selection(i,j),slots=int(m.sum()),
                                 unavailable=int((m&~valid).sum()),band_toxic=int(y[m].sum()),
                                 matched_band_toxic=int(y[valid].sum()),
                                 local_bert=stats(y[valid],b[valid])['macro_f1'],
                                 local_llm=stats(y[valid],q[valid])['macro_f1'],
                                 local_tp=int(y[valid]@q[valid]),
                                 grid_n=int((hi-lo>=width).sum()),
                                 improved=int(((vals[i]>start+1e-12)&(hi-lo>=width)).sum()),
                                 delta=v-start,**sc))
    save(out,'broad_scan',scan)
    # Each validation group is held out once per repeat. Fitting sees no fold labels.
    gids,gi=np.unique(g,return_inverse=True)
    is_pos=np.bincount(gi,weights=y)>0
    cuts=np.arange(1,101)/100
    raw=(p[:,None]>=cuts).astype(int)
    runs=[]
    folds=[]
    for seed in range(SEED,SEED+20):
        rng=np.random.default_rng(seed)
        fold=np.zeros(len(gids),int)
        for level in (True,False):
            a=rng.permutation(np.where(is_pos==level)[0])
            fold[a]=rng.permutation(5)[np.arange(len(a))%5]
        for mode in ['default','refit']:
            ref=np.zeros_like(y)
            decisions={w:y*0 for w in (20,30)}
            used={w:0 for w in decisions}
            for k in range(5):
                test=fold[gi]==k
                train=~test
                if mode=='default':
                    cut=.5
                else:
                    tp=(y*train)@raw
                    fp=((1-y)*train)@raw
                    pos=y[train].sum()
                    cut=cuts[f1(tp,fp,pos,train.sum()-pos).argmax()]
                values,size,b=grid(train,cut)
                ref[test]=b[test]
                base_f=stats(y[train],b[train])['macro_f1']
                for w in decisions:
                    i,j,best=choose(values,size,w)
                    policy=dict(reviewer='none',lower=None,upper=None)
                    selected=np.zeros_like(train)
                    if best>base_f+1e-12:
                        selected=test&(p>=lo[j]/100)&(p<hi[j]/100)
                        policy=selection(i,j)
                    new=np.where(selected&(z[i]>=0),z[i],b)
                    decisions[w][test]=new[test]
                    used[w]+=int(selected.sum())
                    folds.append(dict(seed=seed,fold=k,variant=mode,min_width=w/100,
                                      cutoff=cut,**policy,held_n=int(test.sum()),slots=int(selected.sum())))
            ref_f=stats(y,ref)['macro_f1']
            for w,new in decisions.items():
                st=stats(y,new)
                runs.append(dict(seed=seed,variant=mode,min_width=w/100,slots=used[w],
                                 base_macro=ref_f,delta=st['macro_f1']-ref_f,**st))
    save(out,'stability',runs)
    save(out,'fold_choices',folds)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results',type=Path)
    ap.add_argument('data',type=Path,help='CCC Windows data folder with score_only.csv and historical.csv')
    ap.add_argument('--windows',type=Path,help='Optional earlier three-window ZIP for separate RQ3 results')
    ap.add_argument('--out',type=Path,default=Path('replay'))
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data,summary=load_inputs(args.results,args.data,args.out)
    analyze(data,summary,args.out,args.windows)
    print('All offline checks passed. Tables written to',args.out)
