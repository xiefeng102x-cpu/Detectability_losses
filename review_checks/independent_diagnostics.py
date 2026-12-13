"""Referee-only cross-checks. Does not change the manuscript's selection rules or data."""
from pathlib import Path
import sys,os,json,itertools
os.environ.update(STUDY_REPLAY='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import prospective as p
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.stats import t
from sim import kron_all,I2,Z2,X2,H2,HS_DAG2,PAULI_MAP
OUT=ROOT/'review'
# Marginalisation over the unobserved component must be outside the tensor product.
bar=sum(kron_all([.5*(I2+np.exp(-.35**2/2)*(np.cos(m)*Z2+np.sin(m)*X2))]*6) for m in (-.65,.65))/2
s=pd.read_csv(OUT/'zero_diagnostics.csv')
a=pd.concat(pd.read_csv(f) for f in sorted((ROOT/'study').glob('*_1*.csv')))
a=a[(a.N==80)&~a.case.isin(['clean','omit'])].copy()
keys=['cohort','seed','edge','case','rep','N','label']
s=s.merge(a[keys+['direction','focus','broad','quad','adaptive','action']],on=keys,validate='one_to_one')
for col in ['focus','broad','quad','adaptive']: s[col]=(s[col]<=.05).astype(int)
ops={k:kron_all([PAULI_MAP[ch] for ch in k]) for k in s.label.unique()}
for (k,seed),g in s.groupby(['cohort','seed']):
    stress=(k=='stress')
    model,theta,order=p.fit_model(seed,stress)
    u=model.build_variational_unitary(theta)
    for (edge,case),z in g.groupby(['edge','case']):
        v=p.alternative(model,theta,order,edge,case,stress)
        diff=v@bar@v.conj().T-u@bar@u.conj().T
        for ix,row in z.iterrows():
            s.loc[ix,'population_gap']=np.einsum('ij,ji',ops[row.label],diff).real
assert (s.zero==(s.population_gap.abs()<1e-12)).all()
s['sign_population']=(s.direction*s.population_gap>0).astype(float).where(~s.zero)
s['flipped']=(s.correct!=s.sign_population)&~s.zero
s.to_csv(OUT/'population_reference.csv',index=False)
print(s.groupby('cohort').agg({'zero':'sum','agree':'sum','sign_population':'sum','flipped':'sum'}))
print(s.groupby(['cohort','zero']).agg({'focus':['sum','size'],'quad':'sum'}))
# Complete enumeration of permitted local Pauli bases, both noisy and ideal readout.
j=pd.read_csv(ROOT/'study/contrast.csv')
gates={'X':H2,'Y':HS_DAG2,'Z':I2}
rot={''.join(z):kron_all([gates[x] for x in z]) for z in itertools.product('XYZ',repeat=4)}
C=kron_all([np.array([[.99,.01],[.01,.99]])]*4).real
rows=[]
for row in j.itertuples():
    with np.load(ROOT/f'study/rho_{row.seed}.npz') as rho:
        b,c=rho['null'],rho[row.case]
    for lab,u in rot.items():
        v=np.stack([np.diag(u@r@u.conj().T).real for r in [b,c]])
        def J(x): return .5*np.sum((x[1]-x[0])**2/(x[1]+x[0]))
        obs=J(v@C.T)
        if lab=='ZZZZ': assert abs(obs-row.noisy_Z)<1e-12
        assert obs<=J(v)+1e-12 and J(v)<=row.quantum+1e-12
        rows.append([row.seed,row.case,lab,J(v),obs,obs/row.quantum,row.noisy_Z/row.quantum,row.pairs,row.noisy_Z])
f=pd.DataFrame(rows,columns=['seed','case','basis','J_ideal','J_measured','local_over_Q','Z_over_Q','pairs','noisy_Z'])
f.to_csv(OUT/'pauli81_all.csv',index=False)
best=f.loc[f.groupby(['case','seed']).J_measured.idxmax()].copy()
best['pairs_over_local']=best.pairs/best.J_measured
best.to_csv(OUT/'pauli81_best.csv',index=False)
print(best.groupby('case')[['local_over_Q','Z_over_Q']].median())
print(best[best.seed==9108][['case','basis','pairs_over_local']])
# Separate estimation of Brier skill and the value of choosing between actions.
tr=a[a.cohort=='dev'].copy()
z=a[a.cohort!='dev'].copy()
for ver,cols in [('nine',[c for c in p.FEATURES if c not in ('share','pred_gain')]),('full',p.FEATURES)]:
    x=tr[cols].to_numpy()
    xt=z[cols].to_numpy()
    scale=x.std(0)
    scale[scale<1e-9]=1
    for act in ['focus','broad']:
        model=LogisticRegression(tol=1e-9,max_iter=2000).fit((x-x.mean(0))/scale,tr[act]<=.05)
        z[ver+act]=model.predict_proba((xt-x.mean(0))/scale)[:,1]
    z[ver+'rate']=(np.where(z[ver+'focus']>=z[ver+'broad'],z.focus,z.broad)<=.05).astype(int)
assert (z.fullrate==(z.adaptive<=.05)).all()
z['effect']=z.fullrate-z.ninerate
z['pred_diff']=z.pr_focus-z.pr_broad
z['obs_diff']=(z.focus<=.05).astype(int)-(z.broad<=.05).astype(int)
for k,h in z.groupby('cohort'):
    d=h.groupby('seed').effect.mean()
    print(k,'11-9',d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,19)*d.sem())
    print(h.groupby('action')[['pred_diff','obs_diff']].mean())
z.to_csv(OUT/'action_ablation.csv',index=False)
