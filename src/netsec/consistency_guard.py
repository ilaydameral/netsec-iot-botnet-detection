"""Exact, finite-sample label-consistency checks; not a generalization guarantee."""
import numpy as np


def canonical(x, dtype='float32'):
    z=np.array(x,dtype=np.dtype(dtype).newbyteorder('<'),order='C',copy=True)
    if z.ndim!=2 or not z.shape[1] or not np.isfinite(z).all():
        raise ValueError('Finite nonempty predictor columns required')
    z[z==0]=0
    return z


def partition(x,y,dtype='float32'):
    z=canonical(x,dtype);y=np.asarray(y)
    if y.shape!=(len(z),) or not set(np.unique(y)).issubset({0,1}):
        raise ValueError('Aligned binary labels required')
    keys=z.view(np.dtype((np.void,z.shape[1]*z.dtype.itemsize))).reshape(-1)
    _,inverse,n=np.unique(keys,return_inverse=True,return_counts=True)
    attacks=np.bincount(inverse,weights=y,minlength=len(n)).astype(np.int64)
    benign=n-attacks;mixed=(benign>0)&(attacks>0)
    return inverse,mixed,{'distinct_vectors':len(n),'mixed_vectors':int(mixed.sum()),
                        'mixed_rows':int(n[mixed].sum()),'mixed_benign':int(benign[mixed].sum()),
                        'mixed_attack':int(attacks[mixed].sum()),
                        'minimum_errors':int(np.minimum(benign,attacks).sum())}


def additions(x,y,base,scores):
    """An added column can only refine old groups; inspect every conflicting group."""
    x=canonical(x);y=np.asarray(y);base=np.asarray(base,dtype=int);scores=np.asarray(scores,dtype=float)
    if len(set(base))!=len(base) or not len(base) or (base<0).any() or (base>=x.shape[1]).any():
        raise ValueError('Invalid base columns')
    if scores.shape!=(x.shape[1],) or not np.isfinite(scores).all():raise ValueError('Invalid score order')
    inverse,mixed,before=partition(x[:,base],y)
    groups=[np.flatnonzero(inverse==g) for g in np.flatnonzero(mixed)]
    if not groups:raise ValueError('Base is already consistent; accepted repair is unnecessary')
    order=np.lexsort((np.arange(x.shape[1]),-scores));rows=[]
    for j in order:
        if j in base:continue
        errors=0
        for pos in groups:
            _,inv,n=np.unique(x[pos,j],return_inverse=True,return_counts=True)
            attacks=np.bincount(inv,weights=y[pos],minlength=len(n)).astype(np.int64)
            errors+=int(np.minimum(attacks,n-attacks).sum())
        rows.append({'feature_index':int(j),'score':float(scores[j]),'minimum_errors_after_add':errors})
    eligible=[r for r in rows if r['minimum_errors_after_add']==0]
    if not eligible:raise ValueError('No single addition removes source conflicts; stop without fallback')
    selected=eligible[0]['feature_index']
    indices=np.sort(np.r_[base,selected])
    _,_,after=partition(x[:,indices],y)
    if after['minimum_errors']!=0:raise AssertionError('Refinement check disagrees with full projection')
    return indices,rows,before,after
