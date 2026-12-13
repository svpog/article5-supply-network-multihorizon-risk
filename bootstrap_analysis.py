"""Shared paired resampling, equal empirical mass; protocol section 7."""
import hashlib
import numpy as np
from multihorizon_risk import weights,TOL

def seed(series,topology,N): return int(hashlib.sha256(f'A5_v1|{series}|{topology}|{N}'.encode()).hexdigest()[:8],16)
def indices(n,B,seed_value,strata=None):
    if n<1 or B<1: raise ValueError('empty resample')
    rng=np.random.Generator(np.random.PCG64(seed_value))
    if strata is None: return rng.integers(0,n,size=(B,n))
    strata=np.asarray(strata)
    if strata.shape!=(n,) or any(x is None or str(x)=='nan' for x in strata): raise ValueError('bad strata')
    out=np.empty((B,n),int)
    for s in sorted(set(strata)):
        ids=np.flatnonzero(strata==s); out[:,ids]=rng.choice(ids,size=(B,len(ids)),replace=True)
    return out

def _es(x,alpha):
    n=x.shape[-1]; mass=alpha*n; k=int(np.floor(mass)); beta=mass-k; s=np.sort(x,axis=-1)[...,::-1]; total=s[...,:k].sum(axis=-1)
    if beta: total+=beta*s[...,k]
    return total/mass

def replicates(L,w,alpha,idx):
    L=np.asarray(L,float); w=weights(w,L.shape[1]);idx=np.asarray(idx)
    if not np.isfinite(L).all() or not 0<alpha<=1 or idx.ndim!=2 or idx.shape[1]!=len(L) or not np.issubdtype(idx.dtype,np.integer) or idx.min()<0 or idx.max()>=len(L): raise ValueError('invalid bootstrap input')
    X=L[idx]; Z=X@w; joint=_es(Z,alpha); sep=_es(X.transpose(0,2,1),alpha)@w; D=sep-joint; mean=Z.mean(axis=1)
    if (D<-TOL).any(): raise ArithmeticError('negative D')
    rel=np.divide(D,sep-mean,out=np.full_like(D,np.nan),where=sep-mean>TOL)
    return dict(ES_joint=joint,ES_sep=sep,D=D,meanZ=mean,Drel=rel)
def ci(x):
    x=np.asarray(x,float); good=np.isfinite(x)
    # Do not condition the interval on defined replicates silently.
    return (tuple(np.quantile(x,[.025,.975],method='linear')) if good.all() else (None,None))
def differences(a,b):
    j=a['ES_joint']-b['ES_joint']; s=a['ES_sep']-b['ES_sep']; d=a['D']-b['D']
    return dict(delta_joint=j,delta_sep=s,delta_D=d,inversion_fraction=float(np.mean((abs(j)>TOL)&(abs(s)>TOL)&(j*s<0))))
