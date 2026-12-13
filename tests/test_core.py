from fractions import Fraction
import numpy as np
import pytest
from scipy.optimize import linprog
from multihorizon_risk import *
from ranking_analysis import exact_intervals,grid
from bootstrap_analysis import indices,seed,replicates,ci,differences

@pytest.mark.parametrize('alpha,expected',[(.5,3.5),(.375,11/3),(.1,4),(1,2.5)])
def test_fractional_es(alpha,expected):
    assert tail([1,2,3,4],alpha)[0]==pytest.approx(expected)

def test_ties_weighted():
    e,q,c,_=tail([3,3,1],.25,[.1,.4,.5]);assert e==pytest.approx(3);np.testing.assert_allclose(q,[.2,.8,0]);assert c==3

@pytest.mark.parametrize('s',range(10))
def test_lp(s):
    rng=np.random.default_rng(s);L=rng.integers(0,5,(9,4))/5;p=rng.random(9);p/=p.sum();w=rng.random(4);w/=w.sum();alpha=rng.uniform(.03,1)
    r=risk(L,w,alpha,p);z=L@w;lp=linprog(-z,A_eq=np.ones((1,len(z))),b_eq=[1],bounds=list(zip(np.zeros(len(z)),p/alpha)),method='highs');assert lp.success;assert r['ES_joint']==pytest.approx(-lp.fun,abs=1e-10)
    assert r['D']>=-1e-12; assert r['D']==pytest.approx(sum(r['d']),abs=1e-12)
    assert r['common_tail']==(abs(r['D'])<=1e-12)

def test_random_common_tail():
    rng=np.random.default_rng(23)
    for _ in range(1000):
        L=rng.integers(0,4,(rng.integers(2,21),4))/4;w=rng.integers(0,4,4).astype(float)
        if not w.sum():w[0]=1
        w/=w.sum();a=rng.choice([.03,.1,.25,.5,1.]);r=risk(L,w,a)
        assert r['common_tail']==(abs(r['D'])<=1e-12)

def test_weight_inverse():
    T=[5,10,20,100];w=[.4,.3,.2,.1];b=temporal_weights(T,w);np.testing.assert_allclose(inverse_temporal(T,b),w);assert b.sum()==pytest.approx(1);assert np.all(np.diff(b)<=0)
    Q=np.r_[1,np.linspace(0,1,100)][None,:];np.testing.assert_allclose(losses_from_q(Q,T)@w,(1-Q)@b)

def test_inverse_bad():
    with pytest.raises(ValueError):inverse_temporal([2,3],[.4,.3,.2,.1])

@pytest.mark.parametrize('Q',[[0,0,1],[1,1,.2],[1,np.nan,1],[1,0,1.1],[1,0]])
def test_invalid_curves(Q):
    with pytest.raises(ValueError):losses_from_q([Q],[2])

def example():
    a=np.array([[1,0,0,1],[1,0,.2,.2]]+[[1,1,1,1]]*8);b=np.array([[1,0,.02,.46],[1,0,1,1]]+[[1,1,1,1]]*8)
    return losses_from_q(a,[2,3]),losses_from_q(b,[2,3])
def test_spec_counterexample():
    a,b=example();r,s=risk(a,[.5,.5],.1),risk(b,[.5,.5],.1);assert r['ES_joint']==pytest.approx(.625);assert r['ES_sep']==pytest.approx(79/120);assert s['ES_joint']==pytest.approx(.645);assert s['D']==pytest.approx(0,abs=1e-12);assert contrast(r,s)['inversion'];assert not contrast(r,r)['inversion']

def test_invariance():
    a,_=example();w=[.4,.6];r=risk(a,w,.13);p=risk(a[::-1],w,.13);s=risk(a+np.array([.1,.2]),w,.13);h=risk(a*2,w,.13)
    for k in ['ES_joint','ES_sep','D']:assert r[k]==pytest.approx(p[k]);assert h[k]==pytest.approx(2*r[k]);
    assert r['D']==pytest.approx(s['D']);assert risk(a,[1,0],.13)['D']==pytest.approx(0,abs=1e-12);assert risk(a,w,1)['Drel'] is None

def test_post_identity():
    a,_=example();w=np.array([.4,.6]);c=np.array([3/2,4/3]);C=w@c;r=risk(post_losses(a,[2,3]),w,.1);s=risk(a,w*c/C,.1)
    for k in ['ES_joint','ES_sep','D']:assert r[k]==pytest.approx(C*s[k])

def test_exact_rank():
    a,b=example();u=[1.,0.];v=[0.,1.];rows=exact_intervals(a,b,u,v,.1);assert any(r['inversion'] for r in rows);assert rows[0]['left_exact']=='0' and rows[-1]['right_exact']=='1'
    for row in rows:
        x=float((Fraction(row['left_exact'])+Fraction(row['right_exact']))/2);w=[1-x,x];r=contrast(risk(a,w,.1),risk(b,w,.1));assert row['delta_joint']==pytest.approx(r['delta_joint'],abs=1e-12);assert row['delta_sep']==pytest.approx(r['delta_sep'],abs=1e-12)
    for x in np.linspace(0,1,1001):
        q=Fraction(str(x));found=[r for r in rows if (r['kind']=='point' and Fraction(r['left_exact'])==q) or (r['kind']=='open' and Fraction(r['left_exact'])<q<Fraction(r['right_exact']))];assert len(found)==1
        r=contrast(risk(a,[1-x,x],.1),risk(b,[1-x,x],.1));assert found[0]['inversion']==r['inversion'] or min(abs(r['delta_joint']),abs(r['delta_sep']))<2e-12

def test_exact_tie():
    a,_=example();rows=exact_intervals(a,a,[1,0],[0,1]);assert all(r['joint_rank']=='tie_tol' and r['joint_exact_sign']==0 for r in rows)

def test_narrow_interval():
    # A has two intersecting loss lines; B is between their minimum envelope and its shoulders.
    a=np.array([[0.,1.],[1.,0.]]);b=np.full((2,2),.5000000001);rows=exact_intervals(a,b,[1,0],[0,1],.5);open_a=[r for r in rows if r['kind']=='open' and r['joint_rank']=='A'];assert open_a;assert sum(float(Fraction(r['right_exact'])-Fraction(r['left_exact'])) for r in open_a)<1e-8

def test_bootstrap():
    a,b=example();w=[.5,.5];idx=indices(10,50,seed('FAIR','dense',30));assert np.array_equal(idx,indices(10,50,seed('FAIR','dense',30)));r=replicates(a,w,.13,idx);s=replicates(b,w,.13,idx)
    for i,j in enumerate(idx):
        z=risk(a[j],w,.13)
        for k in ['ES_joint','ES_sep','D','meanZ']:assert r[k][i]==pytest.approx(z[k])
    assert differences(r,s)['delta_joint'].shape==(50,);assert ci([1,2,3])==pytest.approx((1.05,2.95));assert ci([1,np.nan])==(None,None)

def test_stratified():
    s=np.array(['a']*3+['b']*4+['c']*2);idx=indices(len(s),100,42,s);assert np.all(s[idx]==s)


@pytest.mark.parametrize("alpha,expected_q,cut",[
    (.30,[1/3,2/3,0,0,0],4),
    (.45,[2/9,4/9,1/6,1/6,0],2),
    (.60,[1/6,1/3,1/4,1/4,0],2),
    (1.,[.1,.2,.15,.15,.4],1),
])
def test_two_tied_clusters_exact_boundary(alpha,expected_q,cut):
    x=np.array([4.,4.,2.,2.,1.]);p=np.array([.1,.2,.15,.15,.4]);q0=np.array(expected_q)
    e,q,c,_=tail(x,alpha,p)
    assert c==cut
    np.testing.assert_allclose(q,q0,rtol=0,atol=2e-15)
    assert e==pytest.approx(q0@x,abs=2e-15)
    perm=np.array([4,2,0,3,1]);ee,qq,cc,_=tail(x[perm],alpha,p[perm])
    assert cc==cut and ee==pytest.approx(e,abs=2e-15)
    np.testing.assert_allclose(qq,q0[perm],rtol=0,atol=2e-15)

@pytest.mark.parametrize("n,alpha",[(10,.1),(20,.15),(193,.1),(200,.05),(3,1.)])
def test_equal_mass_canonical(n,alpha):
    x=np.repeat(np.arange(n//2+1),2)[:n].astype(float)
    e,q,c,_=tail(x,alpha)
    mass=Fraction(str(alpha))*n;k=mass.numerator//mass.denominator;beta=mass-k
    y=np.sort(x)[::-1];expected=(sum(y[:k])+(float(beta)*y[k] if beta else 0))/float(mass)
    assert e==pytest.approx(expected,abs=1e-12)
    assert q.sum()==pytest.approx(1,abs=1e-14)
    assert np.all(q<=1/(n*alpha)+1e-14)
    assert np.all(q[x==c]==q[x==c][0])

def test_near_zero_not_equality():
    L=np.array([[.5,.5-4e-13],[.5-4e-13,.5]])
    r=risk(L,[.5,.5],.5)
    assert r['equality_status']=='unresolved_near_zero' and not r['common_tail']

def test_lipschitz_centered():
    rng=np.random.default_rng(2026)
    for _ in range(50):
        L=rng.uniform(0,1,(13,4));u=rng.dirichlet(np.ones(4));v=rng.dirichlet(np.ones(4))
        assert abs(risk(L,u,.13)['ES_joint']-risk(L,v,.13)['ES_joint'])<=np.linalg.norm(u-v,1)/2+TOL
