"""Independent Pass A. Run with python review/audit_xxz.py from any directory.
Inputs are stored per-trial p-values and optimised angles, not simulated new trials.
All energies/contrasts are rebuilt without importing any study module.
"""
from pathlib import Path
from itertools import combinations, product
from functools import reduce
from collections import Counter
import csv, json, re
import numpy as np
import pandas as pd
from scipy.linalg import solve_sylvester, expm
from scipy.stats import t
import qiskit
from qiskit.quantum_info import Statevector, Operator
from qiskit.transpiler import CouplingMap
# Manuscript line map for the reviewed revision.
locmap={'main.tex:12': 'main.tex:52', 'main.tex:90': 'main.tex:129', 'main.tex:112': 'main.tex:149', 'main.tex:114': 'main.tex:151', 'main.tex:117': 'main.tex:154', 'main.tex:120': 'main.tex:157', 'main.tex:122': 'main.tex:159', 'main.tex:132': 'main.tex:167', 'main.tex:137': 'main.tex:176', 'main.tex:139': 'main.tex:178', 'main.tex:141': 'main.tex:180', 'main.tex:155': 'main.tex:196', 'main.tex:157': 'main.tex:198', 'main.tex:163': 'main.tex:202', 'main.tex:165': 'main.tex:206', 'main.tex:168': 'main.tex:209', 'main.tex:174': 'main.tex:219', 'main.tex:176': 'main.tex:222', 'main.tex:181': 'main.tex:225', 'main.tex:183': 'main.tex:227', 'main.tex:186': 'main.tex:232', 'main.tex:195': 'main.tex:242', 'main.tex:198': 'main.tex:245', 'main.tex:222': 'main.tex:267', 'main.tex:225': 'main.tex:272', 'main.tex:233': 'main.tex:278', 'main.tex:237': 'main.tex:282', 'main.tex:239': 'main.tex:287', 'main.tex:242': 'main.tex:291', 'main.tex:244': 'main.tex:293', 'main.tex:246': 'main.tex:295', 'main.tex:261': 'main.tex:311', 'main.tex:265': 'main.tex:319', 'main.tex:267': 'main.tex:321'}
R=Path(__file__).resolve().parents[1]
audit=[]
def lines(path):
    return (R/path).read_text('utf8').splitlines()
def tex(name):
    for i,s in enumerate(lines('tables/'+name+'.tex'),1):
        yield f'tables/{name}.tex:{i}', [a.strip() for a in s.rstrip('\\ ').split('&')]
def check(loc,title,recorded,recalc,source):
    if isinstance(loc,int):
        loc=('main.tex:' if loc>0 else 'supplement.tex:')+str(abs(loc))
    loc=locmap.get(loc,loc)
    f,l=loc.split(':')
    quote=lines(f)[int(l)-1]
    a=str(recorded)
    if recalc is None: status='UNVERIFIABLE'
    elif a.startswith('<'): status='PASS' if recalc<float(a[1:]) else 'FAIL'
    elif isinstance(recalc,str): status='PASS' if a==recalc else 'FAIL'
    else:
        tol=.5*10**(-len(a.split('.')[1])) if '.' in a else 0.
        status='PASS' if abs(float(a)-recalc)<=tol+1e-13 else 'FAIL'
    audit.append([loc,title,a,recalc,source,status,quote])
def load(name):
    return pd.concat([pd.read_csv(p,keep_default_na=False) for p in sorted((R/'data').glob(name+'_*.csv'))])
X='data/xxz_91*.csv'
Y='data/match_91*.csv'
A='study/asym.csv'
D='data/xxz_91*.json + study/rho_91*.npz + independent Qiskit transpilation'
J=D+' + study/contrast.csv, SLD Sylvester equation and weighted least squares'
x=load('xxz')
y=load('match')
a=pd.read_csv(R/A)
ledger=pd.read_csv(R/'study/contrast.csv').set_index(['seed','case'])
cols=['single','parity','hist','oracle','energy','oa']
seeds=sorted(x.seed.unique())
for df,keys,tests in [(x,['case','B'],cols),(y,['p','mode','B'],['null','alt']),(a,['mode','T'],['null','alt'])]:
    assert not df.duplicated(keys+['seed','rep']).any()
    assert set(df.groupby(keys+['seed']).size())=={60}
    assert set(df.groupby(keys).size())=={720}
    pv=df[tests].to_numpy()
    assert np.allclose(pv*251,np.round(pv*251)) and pv.min()>0 and pv.max()<=1
    df[tests]=(df[tests]<=.05).astype(int)
assert (y.shots*np.where(y['mode'].isin(['cross','bias']),2,1)==y.B).all()
assert (a.shots*np.where(a['mode'].isin(['cross','both']),320,160)==a['T']).all()
def xx(case,b,metric):
    return x.loc[(x.case==case)&(x.B==b)].groupby('seed')[metric].sum()
def yy(mode,b,metric,p=.02):
    return y.loc[(y['mode']==mode)&(y.B==b)&(y.p==p)].groupby('seed')[metric].sum()
def aa(mode,k,metric):
    return a.loc[(a['mode']==mode)&(a['T']==k*1000),metric].mean()
for loc,(case,b,*vals) in tex('xxz'):
    c={'Matched null':'null','Compilation':'compile','Phase':'phase','Drift':'drift'}[case]
    for m,v in zip(cols,vals,strict=True):
        check(loc,f'{c} B={b} {m}',v,xx(c,int(b),m).sum()/720,X)
for loc,(mode,b,*vals) in tex('match'):
    c=dict(zip(['Raw','Known rates','Cross-calibrated','Biased calibration'],['raw','known','cross','bias']))[mode]
    for (p,m),v in zip(product([.01,.02],['null','alt']),vals,strict=True):
        check(loc,f'{c} B={b} p={p} {m}',v,yy(c,int(b),m,p).sum()/720,Y)
for loc,(k,*vals) in tex('asym'):
    for (mode,m),v in zip(product(['raw','cross','mask','both'],['null','alt']),vals,strict=True):
        check(loc,f'{mode} T={k}k {m}',v,aa(mode,int(k),m),A)
for l in [12,141]:
    for m,v in [('single','49.0'),('parity','96.3')]:
        check(l,'compile B=50 '+m+' %',v,xx('compile',50,m).sum()/7.2,X)
for m,v in [('single',353),('parity',693)]:
    check(141,'compile B=50 '+m,v,xx('compile',50,m).sum(),X)
check(141,'hist %','93.6',xx('compile',50,'hist').sum()/7.2,X)
for l,c,b,m,v in [(132,'phase',50,'hist','3.5'),(132,'phase',50,'energy','89.6'),(132,'phase',50,'oa','29.0'),(132,'phase',200,'energy',100),(132,'phase',200,'oa','99.6'),(198,'compile',1000,'energy','77.8'),(198,'compile',1000,'parity',100),(198,'compile',1000,'hist',100)]:
    check(l,f'{c} B={b} {m} %',v,xx(c,b,m).sum()/7.2,X)
for b,c,m,v in [(200,'raw','null','93.9'),(200,'cross','null','5.6'),(200,'cross','alt','98.3'),(50,'cross','alt','81.4'),(50,'known','alt','94.9'),(1000,'bias','null','59.6')]:
    check(157 if c=='bias' else 155,f'drift B={b} {c} {m} %',v,yy(c,b,m).sum()/7.2,Y)
for l,c,m,v in [(157,'cross','null','69.6'),(-267,'cross','null','69.6'),(157,'both','null','4.0'),(157,'both','alt','98.5')]:
    check(l,f'asym T=32000 {c} {m} %',v,100*aa(c,32,m),A)
diffs=[xx('compile',50,'parity')-xx('compile',50,m) for m in ['single','hist']]+[yy('cross',200,'null')-yy('raw',200,'null'),yy('cross',50,'alt')-yy('known',50,'alt')]
for i,(delta,(loc,(name,*vs))) in enumerate(zip(diffs,tex('contrasts'))):
    change=delta/60
    mu=change.mean()
    vals=[mu]
    for k in [1,15]:
        half=t.ppf(1-.025/k,len(delta)-1)*change.sem()
        vals.extend([mu-half,mu+half])
    vals.extend([(delta>0).sum(),(delta<0).sum()])
    for m,v,n in zip(['mean','lower','upper','Bonf.lower','Bonf.upper','wins','losses'],re.findall(r'[+-]?\d+(?:\.\d+)?',' '.join(vs)),vals,strict=True):
        check(loc,name+' '+m,v,n,X if i<2 else Y)
    if i<2:
        for m,v,n in zip(['mean','lower','upper'],[['0.472','0.211','0.734'],['0.026','-0.006','0.058']][i],vals):
            check(141,name+' '+m,v,n,X)

I=np.eye(2)
X2=np.array([[0,1],[1,0]])
Y2=np.array([[0,-1j],[1j,0]])
Z=np.diag([1,-1])
def kron(*args):return reduce(np.kron,args)
def site(p,i):return kron(*[p if j==i else I for j in range(4)])
def chain(p):return sum(site(p,i)@site(p,i+1) for i in range(3))
H2=chain(X2)+chain(Y2)+1.5*chain(Z)
H1=.2*sum(site(Z,i) for i in range(4))
H=H1+H2
E0=np.linalg.eigvalsh(H)[0]
check(-92,'ground energy','-7.57467358',E0,'main.tex:109-110 direct eigvalsh')
U=expm(-1j*np.pi*kron(Y2,Z)/8)
for p,v in [(0,0),(.02,'0.02596'),(.1,'0.11556')]:
    def channel(r):return (1-p)*r+(p/3)*sum(M@r@M for M in [X2,Y2,Z])
    gap=kron(channel((X2-Z)/np.sqrt(2)),channel((I+Z)/2))
    check(-85,f'interleaved p={p}',v,np.trace(U@gap@U.conj().T@kron(X2,I)).real,'supplement.tex:82-85 explicit two-qubit matrices')
def classical(p,q):return .5*np.sum((p-q)**2/(p+q))
def bit(a,b):return kron(*[np.array([[1-a,b],[a,1-b]])]*4)
F=bit(.01,.01)
z=np.stack([site(Z,i).diagonal() for i in range(4)],axis=1)
features=np.column_stack([z]+[z[:,i]*z[:,j] for i,j in combinations(range(4),2)])
def fitted(p,q,d):
    weights=np.sqrt((p+q)/2)
    design=weights[:,None]*np.column_stack((np.ones(16),features[:,:d]))
    coef=np.linalg.lstsq(design,(q-p)/(2*weights),rcond=None)[0]
    return np.linalg.norm(design@coef)**2
def compile_pair(th,seed,degree):
    qc=qiskit.QuantumCircuit(4)
    it=iter(th)
    for layer in range(2):
        for i in range(4):
            qc.ry(next(it),i)
            qc.rz(next(it),i)
        for i in range(3):
            for gate in [qc.rxx,qc.ryy,qc.rzz]:gate(next(it),i,i+1)
    circuit=qiskit.transpile(qc,optimization_level=3,basis_gates=['rz','sx','x','cx'],coupling_map=CouplingMap.from_line(4),seed_transpiler=int(seed),initial_layout=[0,1,2,3],approximation_degree=degree)
    axes=[3-j for j in circuit.layout.final_index_layout()]
    psi=Statevector(circuit).data.reshape((2,)*4).transpose(axes).ravel()
    target=Statevector(qc).data.reshape((2,)*4).T.ravel()
    pure=np.diag([1.]+[0.]*15)
    noisy=pure.copy()
    for inst in circuit.data:
        inds=[circuit.find_bit(wire).index for wire in inst.qubits]
        gate=Operator(np.eye(16)).compose(Operator(inst.operation),qargs=inds).data
        pure=gate@pure@gate.conj().T
        dm=gate@noisy@gate.conj().T
        p=.01 if len(inds)==2 else .002
        labels=[3-k for k in inds]
        terms=[kron(*[ops[labels.index(i)] if i in labels else I for i in range(4)]) for ops in product([I,X2,Y2,Z],repeat=len(inds))]
        noisy=(1-p)*dm+p/(len(terms)-1)*sum(g@dm@g.conj().T for g in terms[1:])
    def logical(m):return m.reshape((2,)*8).transpose(axes+[i+4 for i in axes]).reshape(16,16)
    err=abs(logical(pure)-np.outer(psi,psi.conj())).max()
    return circuit.count_ops()['cx'],np.vdot(psi,H@psi).real,logical(noisy),1-abs(np.vdot(target,psi))**2,np.vdot(target,H@target).real-E0,err
records=[]
phases=[]
errors=[]
for loc,(seed,*vals) in tex('instances'):
    seed=int(seed)
    js=json.loads((R/f'data/xxz_{seed}.json').read_text())
    states=np.load(R/f'study/rho_{seed}.npz')
    assert js['seed']==seed and len(js['theta'])==34 and js['converged']
    out=[]
    for case,degree in [('null',1.),('compile',.99)]:
        cx,e,rho,infid,exc,err=compile_pair(js['theta'],seed,degree)
        errors.append((err,abs(rho-states[case]).max(),infid if case=='null' else 0,exc))
        eg=np.trace(H@rho).real
        em=np.trace((.98*H1+.98**2*H2)@rho).real
        out.append([cx,e,eg,em])
        assert np.allclose(out[-1],[js[case][k] for k in ['cx','ideal','gate','measured']],atol=1e-9,rtol=0)
    r=states['null']
    phase=expm(-.275j*site(Z,1)@site(Z,2))
    assert np.max(abs(phase@r@phase.conj().T-states['phase']))<1e-12
    for case in ['phase','compile']:
        s=states[case]
        M=(r+s)/2
        L=solve_sylvester(M,M,s-r)
        jq=np.trace(M@L@L).real
        _,vec=np.linalg.eigh(L)
        assert abs(jq-classical(*[(vec.conj().T@u@vec).diagonal().real for u in [r,s]]))<1e-10
        p0,q0=r.diagonal().real,s.diagonal().real
        p,q=F@p0,F@q0
        assert np.max(abs(q-js['prob'][case]['ZZZZ']))<1e-10
        j0,j,jp,jsi=classical(p0,q0),classical(p,q),fitted(p,q,10),fitted(p,q,4)
        assert min(np.diff([0,jsi,jp,j,j0,jq,1]))>=-1e-12
        assert np.allclose([jq,j0,j,jp,jsi],ledger.loc[(seed,case)].to_numpy(),rtol=0,atol=1e-11)
        if case=='phase':phases.append((jq,j))
    d=np.subtract(out[1],out[0])
    records.append([*d,np.sum(abs(p-q))/2,jq,j0,j,jp,jsi])
    for name,v,n in zip(['cx0','cx1','ideal','gate','readout','1000J','r1%','r2%'],vals,[out[0][0],out[1][0],*d[1:],1000*j,100*jsi/j,100*jp/j],strict=True):
        check(loc,f'{seed} {name}',v,n,D if name in ['cx0','cx1','ideal','gate','readout'] else J)
dc,de,dg,dr,tv,jq,j0,j,jp,jsi=np.array(records).T
for name,v,n in [('TV min','0.030',min(tv)),('TV max','0.105',max(tv)),('r1 median','0.085',np.median(jsi/j)),('r2 median','0.949',np.median(jp/j)),('r1 min','0.00051',min(jsi/j)),('r1 max','0.961',max(jsi/j)),('TV positive',12,sum(tv>0))]:
    check(137,name,v,n,J)
for name,v,n in [('before/JQ','0.389',j0/jq),('after/JQ','0.347',j/jq),('augmented/JQ','0.340',jp/jq),('single/JQ','0.027',jsi/jq),('SNR cost ratio','11.37',jp*(1-jsi)/(jsi*(1-jp)))]:
    check(139,name,v,np.median(n),J)
for name,v,n in [('CX decrease',12,dc<0),('ideal energy increase',12,de>0),('measured energy decrease',9,dr<0)]:check(198,name,v,sum(n),D)
check(-244,'phase median JQ','0.05042',np.median(np.array(phases)[:,0]),J)
check(-244,'compile median JQ','0.03028',np.median(jq),J)
check(-244,'phase J zero','<1e-12',max(np.array(phases)[:,1]),J)
err,dm,inf,ex=np.max(errors,axis=0)
check(-94,'zero noise residual','<1e-10',err,D)
check(-94,'reference infidelity','<1.3e-9',inf,D)
check(-92,'max fitted excess','<4.7e-7',ex,D)
check(-92,'fits converged',12,sum(json.loads(p.read_text())['converged'] for p in (R/'data').glob('xxz_*.json')),D)
check(-94,'Qiskit version for replication','2.3.1',qiskit.__version__,'qiskit.__version__')
check(-244,'independent density residual','<1e-9',dm,D)
check(-267,'residual TV','<1e-12',a.loc[a['mode']=='both','residual_TV'].max(),A)
for k,rate,v in [(0,(.005,.025),'0.015'),(1,(.015,.055),'0.035')]:
    check(-256,f'masked rate {k}',v,sum(rate)/2,'code/interface.py and bit averaging')
check(112,'fit count',12,len(seeds),X)
check(114,'trials per fit',60,x.rep.nunique(),X)
check(114,'one and two-site count',66,3*z.shape[1]+9*len(list(combinations(range(4),2))),'code/sim.py:369-386')
check(114,'augmented means',10,features.shape[1],D)
check(114,'histogram cells',16,len(z),D)
check(-122,'decisions per cell',720,min(y.groupby(['mode','p','B']).size()),Y)
check(-258,'decisions per cell',720,min(a.groupby(['mode','T']).size()),A)
with (R/'review/audit_xxz.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['location','claim','stated','recomputed','source','status','quote'])
    w.writerows(audit)
print(Counter(row[5] for row in audit))
for row in audit:
    if row[5]!='PASS':print(row[:6])
print('errors:',err,dm,inf,ex)

