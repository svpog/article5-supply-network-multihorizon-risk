from pathlib import Path
import json
import numpy as np,pandas as pd,pytest,yaml
from data_loader import ARCH,RHO,fair_cells
from public_run import run_fair
from generate_figures import figures
from multihorizon_risk import losses_from_q

def test_synthetic_end_to_end(tmp_path):
    # This fixture is not a FAIR simulation or a sample of FAIR rows.
    rows=[]
    for i in range(8):
        for j,a in enumerate(ARCH):
            q=np.r_[1,np.minimum(1,np.linspace(.1+i/30,1,100)+(j/20)*np.linspace(0,1,100))]
            L=losses_from_q(q[None,:],[5,10,20,100])[0]
            rows.append(dict(topology='synthetic',N=30,paired_id=str(i),config=a,valid=i!=0,**dict(zip(RHO,1-L))))
    d=pd.DataFrame(rows);cfg=yaml.safe_load(Path('config.yaml').read_text());cfg['bootstrap_B']=20;cfg['exact_cells']=[['synthetic',30]]
    run_fair(d,cfg,tmp_path);r=pd.read_csv(tmp_path/'A5_risk.csv');assert len(r)==66;assert len(r[r.primary])==6;assert len(pd.read_csv(tmp_path/'A5_contrasts.csv'))==22
    assert len(pd.read_csv(tmp_path/'A5_rank_grid.csv'))==202;assert len(pd.read_csv(tmp_path/'A5_rank_intervals.csv'))>0
    z=np.load(tmp_path/'bootstrap_indices.npz');assert z['base_synthetic_30'].shape==(20,7);assert np.array_equal(z['base_synthetic_30'],z['post_synthetic_30']);assert z['pessimistic_synthetic_30'].shape==(20,8)
    for lang in ['uk','en']: figures(tmp_path,tmp_path/'plots',lang)
    assert len(list((tmp_path/'plots').glob('*.png')))==8;assert len(list((tmp_path/'plots').glob('*.pdf')))==8

def test_pair_alignment():
    rows=[]
    for a in ARCH:
        for i in ['z','a']:
            rows.append(dict(topology='synthetic',N=30,paired_id=i,config=a,valid=i=='z',**dict(zip(RHO,[.2,.4,.6,.8]))))
    d=pd.DataFrame(rows).sample(frac=1,random_state=1);_,_,ids,L=next(fair_cells(d,True));assert ids==['a','z'];np.testing.assert_allclose(L['L3'][0],np.array([5,10,20,100])/np.array([6,11,21,101]))
