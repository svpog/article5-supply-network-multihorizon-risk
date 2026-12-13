"""A5 equations (1)-(21), finite-distribution upper-tail ES."""
import numpy as np
from fractions import Fraction
TOL=1e-12

def weights(w,m):
    w=np.asarray(w,dtype=float)
    if w.shape!=(m,) or not np.isfinite(w).all() or (w<0).any() or abs(w.sum()-1)>TOL: raise ValueError('invalid horizon weights')
    return w/w.sum()

def probabilities(p,n):
    if n<1: raise ValueError('empty sample')
    p=np.full(n,1/n) if p is None else np.asarray(p,dtype=float)
    if p.shape!=(n,) or not np.isfinite(p).all() or (p<=0).any() or abs(p.sum()-1)>TOL: raise ValueError('invalid probabilities')
    return p/p.sum()

def horizons(T):
    a=np.asarray(T)
    if a.ndim!=1 or not len(a) or not np.issubdtype(a.dtype,np.integer) or a[0]<1 or (np.diff(a)<=0).any(): raise ValueError('invalid horizons')
    return a

def temporal_weights(T,w):
    T=horizons(T); w=weights(w,len(T)); t=np.arange(T[-1]+1)
    return (t[:,None]<=T)@(w/(T+1))

def inverse_temporal(T,b):
    T=horizons(T); b=np.asarray(b,float)
    if b.shape!=(T[-1]+1,) or not np.isfinite(b).all() or (b<0).any() or (np.diff(b)>TOL).any() or abs(b.sum()-1)>TOL: raise ValueError('invalid temporal weights')
    w=(T+1)*(b[T]-np.r_[b,0.][T+1]); w=weights(w,len(T))
    if not np.allclose(temporal_weights(T,w),b,rtol=0,atol=TOL): raise ValueError('not block-constant')
    return w

def losses_from_q(Q,T,atol=1e-10):
    T=horizons(T); Q=np.asarray(Q,float)
    if Q.ndim!=2 or not len(Q) or Q.shape[1]!=T[-1]+1 or not np.isfinite(Q).all(): raise ValueError('invalid Q shape/finite')
    if Q.min()<-atol or Q.max()>1+atol or np.max(abs(Q[:,0]-1))>atol or (np.diff(Q[:,1:],axis=1)<-atol).any(): raise ValueError('Q convention/range/monotonicity')
    return np.cumsum(1-Q,axis=1)[:,T]/(T+1)

def _exact_probabilities(p):
    # Treat equal empirical probabilities as exactly 1/n; otherwise use
    # normalized shortest-decimal masses, not independent rounded sums.
    if np.all(p == p[0]):
        return [Fraction(1,len(p))]*len(p)
    pp=[Fraction(str(z)) for z in p]; total=sum(pp)
    return [z/total for z in pp]

def tail(x,alpha,p=None):
    x=np.asarray(x,float)
    if x.ndim!=1 or not np.isfinite(x).all() or not 0<alpha<=1: raise ValueError('invalid ES inputs')
    p=probabilities(p,len(x)); order=np.argsort(-x,kind='stable'); cum=np.cumsum(p[order]); cum[-1]=1.
    i=min(np.searchsorted(cum,alpha,side='left'),len(x)-1)
    # At a mass boundary use one rational probability convention for both
    # the threshold and allocation; do not mix a rational cut with float mass.
    exact=np.min(np.abs(cum-alpha))<=TOL
    if exact:
        pp=_exact_probabilities(p); target=Fraction(str(alpha)); acc=Fraction(0)
        i=None
        for ii,j in enumerate(order):
            acc+=pp[j]
            if acc>=target:
                i=ii
                break
        if i is None: raise ArithmeticError('exact tail boundary not found')
    c=x[order[i]]
    above=x>c; tied=x==c; q=np.zeros(len(x))
    if exact:
        upper=sum(z for z,u in zip(pp,above) if u)
        boundary=sum(z for z,u in zip(pp,tied) if u)
        remaining=target-upper
        if not 0<=remaining<=boundary: raise ArithmeticError('invalid exact tail mass')
        q[above]=[float(pp[j]/target) for j in np.flatnonzero(above)]
        q[tied]=[float(pp[j]*remaining/(target*boundary)) for j in np.flatnonzero(tied)]
    else:
        remaining=alpha-p[above].sum(); q[above]=p[above]/alpha
        if remaining < -TOL or remaining-p[tied].sum()>TOL: raise ArithmeticError('invalid tail mass')
        q[tied]=p[tied]*max(0.,remaining)/(alpha*p[tied].sum())
    if abs(q.sum()-1)>TOL or np.any(q>p/alpha+TOL): raise ArithmeticError('invalid dual solution')
    near=bool(np.any((x!=c)&(abs(x-c)<=TOL)))
    return float(q@x),q,c,near

def risk(L,w,alpha,p=None):
    L=np.asarray(L,float)
    if L.ndim!=2 or not L.size or not np.isfinite(L).all(): raise ValueError('invalid loss matrix')
    p=probabilities(p,len(L)); w=weights(w,L.shape[1]); Z=L@w
    marg=[tail(L[:,j],alpha,p) for j in range(len(w))]; es=np.array([x[0] for x in marg]); joint,q,cut,near=tail(Z,alpha,p)
    sep=float(w@es); mean=float(p@Z); D=sep-joint; c=q@L; d=w*(es-c)
    active=np.flatnonzero(w>0); U=np.zeros(len(L),bool); I=np.ones(len(L),bool)
    for j in active:
        U|=L[:,j]>marg[j][2]; I&=L[:,j]>=marg[j][2]
    if min(abs(p[U].sum()-alpha),abs(p[I].sum()-alpha))<=TOL:
        pp=_exact_probabilities(p); target=Fraction(str(alpha)); mass_ok=sum(z for z,u in zip(pp,U) if u)<=target<=sum(z for z,i in zip(pp,I) if i)
    else: mass_ok=p[U].sum()<=alpha<=p[I].sum()
    eq=bool(not np.any(U&~I) and mass_ok)
    if D<-TOL or joint<mean-TOL or abs(d.sum()-D)>TOL or (d<-TOL).any() or (eq and abs(D)>TOL): raise ArithmeticError('risk identities failed')
    # A zero within numerical precision is not proof of exact equality.
    status='common_tail' if eq else ('unresolved_near_zero' if abs(D)<=TOL else 'different_tails')
    return dict(ES_joint=joint,ES_sep=sep,D=D,Drel=D/(sep-mean) if sep-mean>TOL else None,meanZ=mean,marginal_ES=es,c=c,d=d,q=q,cut=cut,common_tail=eq,equality_status=status,near_threshold=near or any(marg[j][3] for j in active),tail_mass=alpha*len(L))

def contrast(a,b):
    j=a['ES_joint']-b['ES_joint']; s=a['ES_sep']-b['ES_sep']; d=a['D']-b['D']
    return dict(delta_joint=j,delta_sep=s,delta_D=d,inversion=bool(abs(j)>TOL and abs(s)>TOL and j*s<0))

def post_losses(L,T): return np.asarray(L)*((horizons(T)+1)/horizons(T))
