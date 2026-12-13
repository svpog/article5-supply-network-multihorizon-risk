"""FAIR adapter. Audit only; no risk measures evaluated here."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from multihorizon_risk import losses_from_q
ARCH={'C1':('offline_oracle','token',1,-1),'C3-static':('offline_oracle','token',3,-1),'C3-greedy':('offline_oracle','central_planner',3,-1),'L1':('coord_greedy','independent',1,2),'G3':('coord_greedy','token',3,-1),'L3':('coord_greedy','token',3,2)}
CELLS={('hierarchical',n) for n in (30,50,80,120,160,200)}|{('dense',n) for n in (30,50,80,120)}
T=[5,10,20,100]; RHO=['rho_T5','rho_T10','rho_T20','rho']
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def audit_fair(raw,metadata,curves=None):
    d=pd.read_csv(raw,low_memory=False,float_precision="round_trip"); m=json.loads(Path(metadata).read_text()); require(m['series_id']=='FAIR' and m['T']==100 and m['n_rows_total']==12000 and m['n_rows_valid']==11712,'metadata mismatch')
    require(len(d)==12000 and d.run_id.notna().all() and d.run_id.is_unique,'run keys/count')
    require(d.valid.dtype==bool and d.valid.sum()==11712,'valid flags')
    require(set(zip(d.topology,d.N))==CELLS and (d.series=='FAIR').all() and (d.T_max==100).all(),'cell/series/time')
    require(set(d.config)==set(ARCH),'architecture set')
    for a,params in ARCH.items():
        require((d.loc[d.config==a,['agent_strategy','coordination_mode','K_agents','r_visibility']].to_numpy()==np.asarray(params,dtype=object)).all(),f'architecture {a}')
    g=d.groupby('paired_id',dropna=False); require(d.paired_id.notna().all() and len(g)==2000 and g.size().eq(6).all() and g.config.nunique().eq(6).all(),'pair groups')
    shared=['topology','N','pair_id','scenario_seed','network_seed','disruption_seed','network_hash','disruption_hash','F0','F_initial_damaged','N_failed_initial','failed_nodes_initial','valid']
    require(d[shared].notna().all().all() and g[shared].nunique(dropna=False).eq(1).all().all(),'shared scenario metadata')
    require(d.groupby(['topology','N']).paired_id.nunique().eq(200).all(),'cell pairs')
    v=d[d.valid].copy(); x=v[RHO].to_numpy(float); require(np.isfinite(x).all() and (x>=-1e-10).all() and (x<=1+1e-10).all(),'rho finite/range')
    require((x>=1/(np.asarray(T)+1)-1e-10).all(),'rho lower bound from Q0')
    require((v.F0>0).all(),'valid F0')
    require(d.loc[~d.valid,'exclusion_reason'].eq('supply_or_demand_destroyed').all(),'exclusion reasons')
    require(np.allclose(v.L_T_cumulative_loss,101*(1-v.rho),atol=1e-10,rtol=0),'loss identity')
    report={'status':'csv_pass_curves_pending','rows':len(d),'valid_rows':len(v),'pairs':len(g),'valid_pairs':v.paired_id.nunique(),'metadata_protocol_version':m.get('protocol_version'),'metadata_commit':m.get('git_commit_hash'),'sha256':{'raw':sha(raw),'metadata':sha(metadata)},'cells':[{'topology':t,'N':int(n),'valid_pairs':int(k)} for (t,n),k in v.groupby(['topology','N']).paired_id.nunique().items()]}
    if curves is not None:
        p=Path(curves); q=pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p,float_precision="round_trip")
        require(set(['run_id','t','Q'])<=set(q.columns) and q[['run_id','t','Q']].notna().all().all(),'curve schema')
        require(not q.duplicated(['run_id','t']).any() and set(q.run_id)==set(v.run_id),'curve keys')
        require(np.isfinite(q.t).all() and (q.t==q.t.astype(int)).all() and q.t.between(0,100).all(),'time indices')
        wide=q.pivot(index='run_id',columns='t',values='Q').reindex(index=v.run_id,columns=range(101)); Q=wide.to_numpy(float)
        L=losses_from_q(Q,T); require(np.allclose(1-L,x,atol=1e-10,rtol=0),'rho reproduction')
        require(np.allclose(Q[:,-1],v.Q_final,atol=1e-10,rtol=0),'Q_final')
        require(np.allclose(Q[:,1],v.F_initial_damaged/v.F0,atol=1e-10,rtol=0),'Q1 vs flow')
        report['sha256']['curves']=sha(p); report['status']='csv_and_curves_pass_code_review_pending';report['curve_rows']=len(q); report['rho_max_abs_diff_by_horizon']={str(t):float(z) for t,z in zip(T,np.max(np.abs(1-L-x),axis=0))}
    return d,report

def fair_cells(d,pessimistic=False):
    for (top,N),cell in d.groupby(['topology','N'],sort=True):
        c=cell.copy() if pessimistic else cell[cell.valid].copy()
        if pessimistic: c.loc[~c.valid,RHO]=1/(np.array(T)+1)
        ids=sorted(c.paired_id.unique()); yield top,int(N),ids,{a:1-c[c.config==a].set_index('paired_id').loc[ids,RHO].to_numpy(float) for a in ARCH}
