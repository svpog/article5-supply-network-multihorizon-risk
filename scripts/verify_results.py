"""Compare reproduced tables against the archived outputs; no fitting."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd

def compare(reference, reproduced):
    report={}; exceptions=[]
    for f in sorted(reference.glob('A5_*.csv')):
        a=pd.read_csv(f,float_precision='round_trip'); b=pd.read_csv(reproduced/f.name,float_precision='round_trip')
        assert a.shape==b.shape and list(a)==list(b),f.name
        diffs=[]
        for c in a:
            if pd.api.types.is_numeric_dtype(a[c]) and not pd.api.types.is_bool_dtype(a[c]):
                assert np.allclose(a[c],b[c],atol=1e-12,rtol=0,equal_nan=True),(f.name,c)
                if a[c].notna().any(): diffs.append(float((a[c]-b[c]).abs().max()))
            elif not a[c].equals(b[c]):
                if f.name=='A5_risk.csv' and c=='near_threshold':
                    idx=a[c]!=b[c]
                    for i in a.index[idx]:
                        exceptions.append(dict(row=int(i),**a.loc[i,['topology','N','variant','alpha','profile','arch']].to_dict(),reference=bool(a.loc[i,c]),reproduced=bool(b.loc[i,c])))
                else: raise AssertionError((f.name,c))
        report[f.name]={'rows':len(a),'max_abs_numeric_diff':max(diffs,default=0.)}
    with np.load(reference/'bootstrap_indices.npz') as a,np.load(reproduced/'bootstrap_indices.npz') as b:
        assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
    for n in ['bootstrap_scenario_ids.json','A5_result_diagnostics.json']:
        assert json.loads((reference/n).read_text())==json.loads((reproduced/n).read_text()),n
    return {'status':'pass_with_diagnostic_warning' if exceptions else 'pass','tables':report,'bootstrap_indices_equal':True,'scenario_ids_equal':True,'tail_status_counts_equal':True,'near_threshold_exceptions':exceptions}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reproduced');p.add_argument('--reference',default=str(Path(__file__).resolve().parent.parent/'results'));a=p.parse_args();print(json.dumps(compare(Path(a.reference),Path(a.reproduced)),indent=2,ensure_ascii=False))
