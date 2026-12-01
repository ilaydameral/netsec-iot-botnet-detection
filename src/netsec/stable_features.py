"""Source-only feature ranking for the explicitly accepted feasibility pilot."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, ks_2samp
from sklearn.feature_selection import mutual_info_classif


def source_sample(meta, allowed_devices, cap=1000, seed=42):
    rng = np.random.default_rng(seed); chosen=[]
    for d in allowed_devices:
        for y in [0, 1]:
            pool=np.flatnonzero(((meta.device_id==d)&(meta.binary_label==y)).to_numpy())
            if len(pool)<4: raise ValueError('Each source-device label needs at least four rows')
            chosen.extend(rng.permutation(pool)[:cap])
    return np.sort(np.asarray(chosen,dtype=int))


def top_indices(score, k):
    score=np.asarray(score,dtype=float)
    if not np.isfinite(score).all() or not 0<k<=len(score): raise ValueError('Invalid feature scores/count')
    return np.sort(np.lexsort((np.arange(len(score)),-score))[:k])


def estimate(x, meta, devices, cap=1000, seed=42, neighbors=3):
    positions=source_sample(meta,devices,cap,seed)
    xs=np.array(x[positions],copy=True);ms=meta.iloc[positions]
    if not np.isfinite(xs).all(): raise ValueError('Nonfinite source predictors')
    scores=pd.DataFrame({'feature_index':np.arange(x.shape[1])})
    ranks=[];benign=[]
    for d in devices:
        take=(ms.device_id==d).to_numpy(); y=ms.binary_label.to_numpy()[take]
        mi=mutual_info_classif(xs[take],y,discrete_features=False,n_neighbors=neighbors,random_state=seed)
        scores[f'mi_device_{d}']=mi
        ranks.append((rankdata(mi,method='average')-1)/(x.shape[1]-1))
        benign.append(xs[take & (ms.binary_label.to_numpy()==0)])
    stability=np.zeros(x.shape[1])
    for i in range(len(benign)):
        for j in range(i):
            for f in range(x.shape[1]):
                stability[f]=max(stability[f],float(ks_2samp(benign[i][:,f],benign[j][:,f],method='asymp').statistic))
    scores['utility']=np.median(ranks,axis=0);scores['stability']=stability
    scores['pooled_mi']=mutual_info_classif(xs,ms.binary_label.to_numpy(),discrete_features=False,n_neighbors=neighbors,random_state=seed)
    if not np.isfinite(scores.to_numpy()).all():raise ValueError('Nonfinite feature ranking')
    return positions,scores


def subsets(scores,k=20,seed=42):
    n=len(scores)
    result={'all115':np.arange(n)}
    for label,weight in [('utility_l0',0),('utility_l05',.5),('utility_l1',1)]:
        result[label]=top_indices(scores.utility-weight*scores.stability,k)
    result['pooled_mi']=top_indices(scores.pooled_mi,k)
    result['stability_only']=top_indices(-scores.stability,k)
    result['random20']=np.sort(np.random.default_rng(seed).choice(n,size=k,replace=False))
    return result
