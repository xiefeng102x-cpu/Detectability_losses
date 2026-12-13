"""Audit of sign denominators. The reviewed source and frozen policy are untouched."""
from pathlib import Path
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd
import numpy as np
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import sim, json
out=ROOT/'review'
@lru_cache(None)
def pauli(label): return sim.kron_all([sim.PAULI_MAP[c] for c in label])
@lru_cache(None)
def relative(seed,edge,case):
    stress=seed>=14000
    angles=np.array(json.loads((ROOT/f'study/angles_{seed}.json').read_text())).reshape(-1,6,2)
    def build(perturb):
        u=np.eye(64)
        for r,a in enumerate(angles):
            final=(r==len(angles)-1 and perturb)
            local=[sim.rz(b)@sim.ry(t+((.30 if stress else .20) if final and case=='angle' and q==edge else 0)) for q,(t,b) in enumerate(a)]
            u=sim.kron_all(local)@u
            for j in (reversed(range(6)) if stress else range(6)):
                nextq=(j+1)%6
                g=sim.build_cnot_matrix(6,j,nextq)
                if final and j==edge and case in ('weak','middle','strong'):
                    g=sim.build_approx_cnot_matrix(6,j,nextq,dict(weak=.2,middle=.5,strong=.8)[case]+(.1 if stress else 0))
                u=g@u
        if perturb and case=='phase':
            u=sim.build_rzz_matrix(6,edge,(edge+1)%6,.55 if stress else .4)@u
        return u
    return build(True)@build(False).conj().T
s=pd.read_csv(ROOT/'study/selection.csv')
s=s[(s.N==80)&(s.case!='omit')].copy()
def norm(row):
    w=relative(row.seed,row.edge,row.case)
    p=pauli(row.label)
    return abs(w@p-p@w).max()
s['comm']=s.apply(norm,axis=1)
s['zero']=s.comm<1e-10
print(s.groupby('zero').agg({'comm':['min','max'],'true_gap':lambda x:abs(x).max()}))
print('Min remaining absolute gap',abs(s[~s.zero].true_gap).min())
assert np.array_equal(s.zero,abs(s.true_gap)<1e-12)
s['agree']=s.correct.where(~s.zero)
s['strict']=(~s.zero)&(s.paid>1)
s['precision']=(s.paid>1)
s['wins']=(s.ratio>1)
s.to_csv(out/'zero_diagnostics.csv',index=False)
def sums(x):
    return dict(n=len(x),zeros=x.zero.sum(),defined=(~x.zero).sum(),
          agree=int(x.agree.sum()),conditional=x.agree.mean(),strict_count=x.strict.sum(),strict_rate=x.strict.mean(),
          precision=x.precision.mean(),old_sign=x.correct.mean(),beats_strongest=x.wins.mean())
a=pd.DataFrame([dict(cohort=k,case=c,**sums(x)) for (k,c),x in s.groupby(['cohort','case'])]+[dict(cohort=k,case='all',**sums(x)) for k,x in s.groupby('cohort')])
a.to_csv(out/'zero_summary.csv',index=False)
print(a.tail(2).to_string(index=False))
