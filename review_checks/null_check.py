"""Post hoc paired-null audit on the frozen 20 internal circuits. Run from the archive root."""
from pathlib import Path
import os,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',STUDY_REPLAY='1')
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import run_p0_ablations as core
# Use the same trial path, 60 repeats per edge with a disjoint stream, no alternative reads.
def run(i):
    return core.run_seed(('test',i),null_only=True)
if __name__=='__main__':
    cols=['cohort','seed','edge','case','rep','oracle_hit','full_quad','fresh_quad','focus','soft_quad','top5_quad','oracle_full','oracle_split','comb_focus','comb_soft','comb_top5']+core.FEATURES
    with ProcessPoolExecutor(4) as p:
        d=pd.DataFrame([r for a in p.map(run,core.FITS['test']) for r in a],columns=cols)
    assert len(d)==3600 and d.case.eq('clean').all()
    d.to_csv(ROOT/'review'/'null_extension.csv',index=False)
    print((d.iloc[:,6:16]<=.05).mean())
