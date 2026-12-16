"""Cluster bootstrap of fixed OOF predictions; does not refit models."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import brentq
from itertools import combinations
from statsmodels.stats.multitest import multipletests


def aligned(data):
    cols = ['Patient_ID','Repeat','y_true','y_prob','y_pred','Random_state','Fold']
    if not set(cols).issubset(data):
        raise ValueError('Missing OOF columns: '+str(set(cols)-set(data)))
    if data[cols].isna().any().any() or data.duplicated(cols[:2]).any():
        raise ValueError('Missing values or duplicate patient/repetition')
    mats = [data.pivot(index='Patient_ID',columns='Repeat',values=c) for c in cols[2:]]
    if any(m.isna().any().any() for m in mats):
        raise ValueError('Incomplete patient/repetition grid')
    y,p,h,seeds,folds = [m.to_numpy() for m in mats]
    if not np.isin(y,[0,1]).all() or not np.all(y==y[:, :1]) or len(np.unique(y))!=2:
        raise ValueError('Inconsistent binary outcomes')
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all() or not np.isin(h,[0,1]).all():
        raise ValueError('Invalid predictions')
    if not np.all(seeds==seeds[:1]):
        raise ValueError('Inconsistent seeds within repetition')
    return mats[0].index, mats[0].columns, y[:,0], p, h, seeds, folds


def weights(y,B,seed):
    if B<1: raise ValueError('Positive bootstrap count required')
    rng=np.random.default_rng(seed); n=len(y); chunks=[]; total=0
    while total<B:
        w=rng.multinomial(n,np.full(n,1/n),size=min(512,B-total))
        w=w[((w@y)>0)&((w@y)<n)]
        chunks.append(w); total+=len(w)
    return np.concatenate(chunks)


def divide(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)


def auc_draws(y,p,w):
    # Weighted Mann–Whitney statistic, including half credit for ties.
    pos=y==1; neg=~pos; wp=w[:,pos]; wn=w[:,neg]
    out=np.empty((len(w),p.shape[1]))
    for r in range(p.shape[1]):
        d=p[pos,r,None]-p[neg,r][None,:]
        k=(d>0)+0.5*(d==0)
        out[:,r]=np.sum((wp@k)*wn,axis=1)/(wp.sum(1)*wn.sum(1))
    return out


def performance(y,p,h,w):
    tp=w@(y[:,None]*h); fp=w@((1-y[:,None])*h)
    fn=w@(y[:,None]*(1-h)); tn=w@((1-y[:,None])*(1-h))
    return {'Accuracy':divide(tp+tn,tp+tn+fp+fn),'AUC':auc_draws(y,p,w),
            'Sensitivity':divide(tp,tp+fn),'Specificity':divide(tn,tn+fp),
            'Precision':divide(tp,tp+fp),'F1':divide(2*tp,2*tp+fp+fn),
            'MCC':divide(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))}


def calibration_draws(y,p,w):
    # Vectorized weighted logistic IRLS; reject separation and singular fits.
    B,R=len(w),p.shape[1]; lp=logit(np.clip(p,1e-6,1-1e-6))
    intercept=np.full((B,R),np.nan); slope=intercept.copy()
    for r in range(R):
        x=lp[:,r]; target=w@y; a=np.zeros(B)
        for _ in range(60):
            q=expit(a[:,None]+x); g=target-(w*q).sum(1); v=(w*q*(1-q)).sum(1)
            step=np.clip(divide(g,v),-5,5); a+=step
            if np.max(np.abs(step))<1e-9: break
        q=expit(a[:,None]+x); ok=np.abs(target-(w*q).sum(1))<1e-7
        intercept[ok,r]=a[ok]
        # In one dimension separation iff class ranges do not overlap strictly.
        lo0=np.min(np.where((w>0)&(y==0),x,np.inf),axis=1); hi0=np.max(np.where((w>0)&(y==0),x,-np.inf),axis=1)
        lo1=np.min(np.where((w>0)&(y==1),x,np.inf),axis=1); hi1=np.max(np.where((w>0)&(y==1),x,-np.inf),axis=1)
        valid=(hi0>lo1)&(hi1>lo0)
        a=np.zeros(B); b=np.zeros(B)
        for _ in range(100):
            q=expit(a[:,None]+b[:,None]*x); e=w*(y-q); v=w*q*(1-q)
            g0=e.sum(1); g1=e@x; v0=v.sum(1); v1=v@x; v2=v@(x*x); det=v0*v2-v1*v1
            da=divide(v2*g0-v1*g1,det); db=divide(v0*g1-v1*g0,det)
            scale=np.maximum(1,np.maximum(abs(da),abs(db))/5); a+=np.where(valid,da/scale,0); b+=np.where(valid,db/scale,0)
            if np.max(np.where(valid,np.maximum(abs(da),abs(db)),0))<1e-8: break
        q=expit(a[:,None]+b[:,None]*x); e=w*(y-q)
        ok=valid&(abs(e.sum(1))<1e-7)&(abs(e@x)<1e-7)&np.isfinite(b)
        slope[ok,r]=b[ok]
    return {'Brier_score':(w@((y[:,None]-p)**2))/w.sum(1)[:,None], 'Calibration_intercept':intercept,'Calibration_slope':slope}


def summarize(data,repeat_metrics,B,seed,calibration=False):
    ids,reps,y,p,h,_,_=aligned(data); w=weights(y,B,seed)
    draws=calibration_draws(y,p,w) if calibration else performance(y,p,h,w)
    rows=[]
    for name,d in draws.items():
        v=repeat_metrics.set_index('Repeat').loc[reps,name].to_numpy(float); good=np.isfinite(v)
        # Fixed set of originally estimable repetitions; reject draws with any failure in that set.
        z=d[:,good]; valid=np.isfinite(z).all(1) if good.any() else np.zeros(B,bool)
        means=z[valid].mean(1) if valid.any() else np.array([])
        lo,hi=np.percentile(means,[2.5,97.5]) if len(means) else (np.nan,np.nan)
        if len(means)<0.95*B:
            print(f"WARNING: {name}: only {len(means)}/{B} estimable draws; CI conditional on estimability.")
        rows.append(dict(Metric=name,Mean=v[good].mean() if good.any() else np.nan,Std=v[good].std(ddof=1) if good.sum()>1 else np.nan,CI95_lower=lo,CI95_upper=hi,N_repeats=int(good.sum()),Bootstrap_samples=len(means),Bootstrap_requested=B,Bootstrap_failed=B-len(means),N_patients=len(ids)))
    return pd.DataFrame(rows)


def curve_bootstrap(data,n_bins,B,seed):
    ids,reps,y,p,h,_,_=aligned(data); w=weights(y,B,seed)
    bins=np.minimum(np.searchsorted(np.linspace(0,1,n_bins+1),p,side="right")-1,n_bins-1); rows=[]
    for j in range(n_bins):
        mask=(bins==j).astype(float); den=w@mask; num=w@(mask*y[:,None]); valid=den>0
        z=divide(num,den); count=valid.sum(1); means=divide(z.sum(1),count)[count>0]
        lo,hi=np.percentile(means,[2.5,97.5]) if len(means) else (np.nan,np.nan)
        rows.append((lo,hi,len(means),int((mask.sum(1)>0).sum())))
    return rows
