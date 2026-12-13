"""Exact piecewise affine ranks for equally probable scenarios.
Rational inputs are constructed from shortest decimal representations of floats.
No epsilon merging; records retain rational boundaries for narrow intervals.
"""
from fractions import Fraction as F
from math import lcm
import numpy as np
from multihorizon_risk import weights,TOL,risk,contrast

def _f(x): return F(str(x))
def _lines(L,u,v):
    L=np.asarray(L,float); u=weights(u,L.shape[1]); v=weights(v,L.shape[1]); u=list(map(_f,u)); v=list(map(_f,v)); u=[x/sum(u) for x in u]; v=[x/sum(v) for x in v]
    rows=[[ _f(x) for x in row] for row in L]
    return [(sum(x*y for x,y in zip(r,u)),sum(x*(z-y) for x,y,z in zip(r,u,v))) for r in rows]

def _scaled(lines):
    den=lcm(*(x.denominator for r in lines for x in r)); return [(int(a*den),int(b*den)) for a,b in lines],den

def _events(lines):
    E={F(0),F(1)}
    for i,(a,b) in enumerate(lines):
        for c,d in lines[:i]:
            if b!=d:
                x=F(c-a,b-d)
                if 0<x<1: E.add(x)
    return E

def _affine(lines,den,x,alpha):
    n=len(lines); mass=alpha*n; k=mass.numerator//mass.denominator; beta=mass-k
    order=sorted(lines,key=lambda r:r[0]*x.denominator+r[1]*x.numerator,reverse=True)
    A=sum(a for a,b in order[:k]); B=sum(b for a,b in order[:k])
    if beta: A+=beta*order[k][0]; B+=beta*order[k][1]
    return F(A)/(mass*den),F(B)/(mass*den)

def _sep(L,u,v,alpha):
    L=np.asarray(L,float); rows=[list(map(_f,r)) for r in L]; n=len(rows); mass=alpha*n;k=mass.numerator//mass.denominator; beta=mass-k
    es=[]
    for col in zip(*rows):
        col=sorted(col,reverse=True); es.append((sum(col[:k])+(beta*col[k] if beta else 0))/mass)
    u=list(map(_f,weights(u,len(es))));v=list(map(_f,weights(v,len(es))));u=[x/sum(u) for x in u];v=[x/sum(v) for x in v]
    return sum(x*y for x,y in zip(es,u)),sum(x*(z-y) for x,y,z in zip(es,u,v))

def exact_intervals(A,B,u,v,alpha=.1):
    A=np.asarray(A,float);B=np.asarray(B,float)
    if A.ndim!=2 or A.shape!=B.shape or not A.size or not np.isfinite(A).all() or not np.isfinite(B).all() or not 0<alpha<=1: raise ValueError('invalid paired matrices')
    alpha=_f(alpha); a,da=_scaled(_lines(A,u,v)); b,db=_scaled(_lines(B,u,v)); E=sorted(_events(a)|_events(b)); sa,sb=_sep(A,u,v,alpha),_sep(B,u,v,alpha); S=(sa[0]-sb[0],sa[1]-sb[1]); eps=_f(TOL); out=[]
    def value(f,x): return f[0]+f[1]*x
    def rank(y): return 'A' if y < -eps else 'B' if y > eps else 'tie_tol'
    def rec(l,r,j,kind):
        x=(l+r)/2; J=value(j,x); P=value(S,x); jr,sr=rank(J),rank(P)
        return dict(kind=kind,lambda_left=float(l),lambda_right=float(r),left_exact=str(l),right_exact=str(r),joint_rank=jr,sep_rank=sr,inversion=jr in ('A','B') and sr in ('A','B') and jr!=sr,delta_joint=float(J),delta_sep=float(P),joint_exact_sign=(J>0)-(J<0),sep_exact_sign=(P>0)-(P<0),status='resolved_rational_decimal')
    for l,r in zip(E,E[1:]):
        mid=(l+r)/2; aa=_affine(a,da,mid,alpha); bb=_affine(b,db,mid,alpha); j=(aa[0]-bb[0],aa[1]-bb[1]); cuts={l,r}
        for f in (j,S):
            if f[1]:
                for level in (F(0),eps,-eps):
                    z=(level-f[0])/f[1]
                    if l<z<r: cuts.add(z)
        cuts=sorted(cuts)
        for x,y in zip(cuts,cuts[1:]):
            out.extend([rec(x,x,j,'point'),rec(x,y,j,'open')])
    out.append(rec(F(1),F(1),j,'point'))
    # Cross-check every exact interval midpoint/endpoint using direct float ES.
    # Avoid repeated sorts in risk(): ES for equal mass is given by the sorted tail formula.
    def fast_es(x):
        mass=float(alpha)*len(x); k=int(np.floor(mass)); beta=mass-k; z=np.sort(x)[::-1]
        return (z[:k].sum()+(beta*z[k] if beta else 0))/mass
    Aes=np.array([fast_es(c) for c in A.T]); Bes=np.array([fast_es(c) for c in B.T]); u=np.asarray(u,float);v=np.asarray(v,float)
    for row in out:
        x=float((F(row['left_exact'])+F(row['right_exact']))/2); w=(1-x)*u+x*v
        j=fast_es(A@w)-fast_es(B@w); s=float((Aes-Bes)@w)
        if max(abs(j-row['delta_joint']),abs(s-row['delta_sep']))>TOL:
            row['status']='unresolved_float_disagreement'
    return out

def grid(A,B,u,v,alpha=.1,steps=100):
    return [dict(lam=float(x),**contrast(risk(A,(1-x)*np.asarray(u)+x*np.asarray(v),alpha),risk(B,(1-x)*np.asarray(u)+x*np.asarray(v),alpha))) for x in np.linspace(0,1,steps+1)]
