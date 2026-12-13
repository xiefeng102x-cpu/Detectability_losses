"""R1 retrospective check, 72,000 preparations. Run python -B review/r1_moments.py.
Reads stored angles and pilot selections. Does not train a model, generate shots or
alter any primary results. Output counts use one row per pilot, across five shifts.
Moment quadrature is exact for the specified Gaussian mixture and RY encoding.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import json, itertools, re
import numpy as np
import pandas as pd
from pathlib import Path
from functools import lru_cache,reduce
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
kron=lambda A:reduce(np.kron,A)
I=np.eye(2)
X=I[::-1]
Z=np.diag([1,-1])
Y=1j*X@Z
exp=np.exp(-.35**2/2)
r=sum(kron([(I+exp*(np.sin(m)*X+np.cos(m)*Z))/2]*6) for m in (-.65,.65))/2
assert abs(np.trace(r)-1)<1e-12
basis=np.arange(64)
def mask(q):
 return (basis>>(5-q))&1
@lru_cache(None)
def gate(q,delta):
 other=(q+1)%6
 if delta==0:
  return np.eye(64)[basis^(mask(q)<<(5-other))]
 h=kron([(X+Z)/np.sqrt(2) if j==other else I for j in range(6)])
 return h@np.diag(np.exp(1j*(np.pi+delta)*mask(q)*mask(other)))@h
def state(seed,q,case):
 theta=np.array(json.loads((ROOT/'study'/f'angles_{seed}.json').read_text())).reshape(-1,6,2)
 stress=seed>=14000
 if case=='angle':theta[-1,q,0]+=.3 if stress else .2
 u=np.eye(64)
 for ix,pars in enumerate(theta):
  u=kron([np.diag(np.exp(np.array([-1j,1j])*b/2))@(I*np.cos(a/2)-1j*Y*np.sin(a/2)) for a,b in pars])@u
  for j in (reversed(range(6)) if stress else range(6)):
   d=(dict(weak=.2,middle=.5,strong=.8)[case]+.1*stress) if ix==len(theta)-1 and j==q and case in ['weak','middle','strong'] else 0
   u=gate(j,d)@u
 if case=='phase':u=np.diag(np.exp(-.5j*(.55 if stress else .4)*(1-2*mask(q))*(1-2*mask((q+1)%6))))@u
 return u

# For Z ~ Gaussian(0,0.35^2), E cos(kZ) = exp^k^2 for k=1,2 where exp=e^(-0.35^2/2).
# A single expectation contains at most one sin or cos per input. A product of
# two expectations has frequencies at most two, so this rule covers V, W and d.
theta=np.arccos((1-exp**4)/(2*(1-exp))-1)
w=(1-exp)/(2*(1-np.cos(theta)))
assert 0<w<.5
for k in (1,2):
    assert abs(1-2*w+2*w*np.cos(k*theta)-exp**(k*k))<1e-14
grid=np.array(list(itertools.product([-1,0,1],repeat=6)))
weights=np.tile(np.prod(np.where(grid==0,1-2*w,w),axis=1)/2,2)
x=np.concatenate([grid*theta+m for m in [-.65,.65]])
z=np.ones((len(weights),1))
for xx in x.T:z=(z[:,:,None]*np.column_stack((np.cos(xx/2),np.sin(xx/2)))[:,None,:]).reshape(len(weights),-1)
assert abs(z.T@(weights[:,None]*z)-r).max()<1e-13
names=[''.join(q) for q in itertools.product('IXYZ',repeat=6) if q.count('I') in [4,5]]
bases=[re.findall('[XYZ]{6}',line)[0] for line in (ROOT/'tables'/'covers.tex').read_text().splitlines()]
hits=np.array([sum(all(q=='I' or p==q for p,q in zip(base,label)) for base in bases)*20 for label in names])
assert len(bases)==15 and len(names)==153 and hits.min()==20

# Pauli grouping and means adapted from the supplied code/moments.py.
def make_map(n,names):
    idx=np.arange(2**n)
    groups={}
    for k,p in enumerate(names):
        x=sum(2**(n-j-1) for j,c in enumerate(p) if c in 'XY')
        a=np.ones(len(idx),complex)*(1j**p.count('Y'))
        for j,c in enumerate(p):
            if c in 'ZY': a*=1-2*((idx>>(n-j-1))&1)
        groups.setdefault(x,[]).append((k,a))
    return [(x,[r[0] for r in rows],np.stack([r[1] for r in rows],axis=1)) for x,rows in groups.items()]
ops=make_map(6,names)
def means(u):
    psi=z@u.T
    out=np.empty((len(psi),sum(len(g[1]) for g in ops)))
    idx=np.arange(psi.shape[1])
    for x,k,a in ops:
        y=(psi*psi[:,idx^x].conj())@a
        assert abs(y.imag).max()<1e-10
        out[:,k]=y.real
    return out

# Match on the experimental unit and the selected label. The archived true_gap
# and ratio are Monte Carlo estimates, used only for sensitivity comparisons.
raw=pd.concat([pd.read_csv(f) for c in ['test','stress'] for f in sorted((ROOT/'study').glob(c+'_*.csv'))])
raw=raw[(raw.N==80)&~raw.case.isin(['omit','clean'])]
keys=['cohort','seed','edge','case','rep','N','label']
mc=pd.read_csv(ROOT/'study'/'selection.csv')
s=raw[keys+['direction']].merge(mc,on=keys,validate='1:1')
assert len(s)==len(raw)==3600
ans=[]
for seed,part in s.groupby('seed'):
    a=means(state(seed,0,'clean'))
    for (left,case),g in part.groupby(['edge','case']):
        b=means(state(seed,left,case))
        d=weights@(b-a)
        V=weights@((b-a-d)**2)
        W=weights@(2-a*a-b*b)
        f=V+W/hits
        gcost=V+W/300
        signal=d*d/f
        assert min(f)>0 and min(gcost)>0 and signal.max()>0
        for trial in g.itertuples():
            k=names.index(trial.label)
            assert abs(hits[k]/300-trial.hit_fraction)<1e-12
            # Clear separation in the pilots under study, not a general threshold.
            assert abs(d[k])<1e-12 or abs(d[k])>3e-6
            zero=abs(d[k])<1e-12
            paid=2/3*f[k]/gcost[k]
            R=paid*signal[k]/signal.max()
            ans.append(dict(cohort=trial.cohort,case=trial.case,n=1,zero=zero,
                defined=not zero,agree_mc=not zero and trial.direction*trial.true_gap>0,
                agree_exact=not zero and trial.direction*d[k]>0,
                sign_changes=not zero and d[k]*trial.true_gap<0,
                strict_mc=not zero and trial.paid>1,strict_exact=not zero and paid>1,
                R_gt1_mc=trial.ratio>1,R_gt1_exact=R>1,
                R_changes=(R>1)!=(trial.ratio>1)))
results=pd.DataFrame(ans)
by_case=results.groupby(['cohort','case']).sum().reset_index()
overall=results.assign(case='all').groupby(['cohort','case']).sum().reset_index()
report=pd.concat([overall,by_case],ignore_index=True)
report.to_csv(HERE/'r1_moments.csv',index=False)
print(report.to_string(index=False))
