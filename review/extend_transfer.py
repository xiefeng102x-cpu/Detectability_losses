"""Exploratory reviewer follow-up, not part of Table 4. No fitting on the shifted circuits."""
from pathlib import Path
import os,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',STUDY_REPLAY='1')
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'code'))
import run_p0_ablations as core
if __name__=='__main__':
    cols=pd.read_csv(R/'results_p0/p0_trials_dev_test.csv',nrows=0).columns
    with ProcessPoolExecutor(4) as pool:
        rows=[r for part in pool.map(core.run_seed,[('stress',i) for i in core.FITS['stress']]) for r in part]
    d=pd.DataFrame(rows,columns=cols)
    assert len(d)==2160 and set(d.seed)==set(range(14000,14020))
    d.to_csv(R/'review/transfer_p0.csv',index=False)
