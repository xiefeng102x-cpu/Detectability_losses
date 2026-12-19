"""Separate implementation of the quantum and measurement checks. Uses Qiskit gates
from the earlier independent audit. All 5,952 distinct unitaries, all coordinates,
plus a balanced sample of matched trials checked without the simulator's sampler."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import csv,sys,hashlib,itertools,functools,json,time
from pathlib import Path
import simulate as sim  # only to obtain unitaries under test, not expectations
R=Path(__file__).resolve().parent
D=R/'base/decision'
sys.path.insert(0,str(D))
from audit_qiskit import qmat
from design import NAMES,FG,HITS,ref,protocol
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator,Pauli
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def keyid(*seq):return hashlib.sha256(str((181226,*seq)).encode()).hexdigest()[:24]
def stream(key,*args):return np.random.default_rng([181226,*key,*args])
def rk(z):return 1+np.sum(z[1:]-z[0]>=-1.e-12)
@functools.lru_cache(None)
def mixing(b):
    qc=QuantumCircuit(6)
    for p,k in enumerate(FG[b][0]):
        if k=='Y':qc.sdg(5-p)
        if k!='Z':qc.h(5-p)
    return Operator(qc).data
states=np.array([[(-1 if c=='1' else 1) for c in f'{i:06b}'] for i in range(64)])
# Numeric bit masks, as opposed to the weight-ordered simulator.
sub=[tuple(j for j,c in enumerate(f'{i:06b}') if c=='1') for i in range(1,64)]
matrix=np.array([states[:,v].prod(1) for v in sub]).T
assert np.array_equal(matrix.T@matrix,64*np.eye(63))
small=[len(k)<=2 for k in sub]
def check(seed,f):
    fname=R/'paths'/f'{seed}.csv'
    for _ in range(1800):
        if fname.exists():break
        time.sleep(1)
    t=json.loads((D/'parameters'/f'{seed}.json').read_text())
    old=read(D/'ledgers'/f'{f}_{seed}.csv')
    rr={(v['id'],int(v['m']),int(v['draw'])):v for v in read(fname)}
    assert len(old)==len(rr)
    for v in old:
        x=rr[v['id'],int(v['m']),int(v['draw'])]
        assert all(v[k]==x[k] for k in ['F','Q','Q120','seed','edge','case','rep','y'])
        assert x['F']==x['first_parity']==x['energy_parity']
    pilot={}
    for m in [20,30,40]:
        with np.load(D/'pilots'/f'{keyid(seed)}_{m}.npz') as g:
            assert np.array_equal(g['hits'],HITS)
            for i,b in zip(g['ids'],g['sums']):pilot[i]=np.concatenate([pilot[i],b],axis=1) if m>20 else b
        for ident,h in pilot.items():
            z=(h[1]-h[0])/HITS
            a=z.sum(0); b=(z**2).sum(0)
            sq=(m-1)*a*a/(m*b-a*a+m*m*(m-1)*1.e-6)
            x=rr[ident,m,0]
            j=int(x['k'])
            assert max(sq)-sq[j]<1.e-7 and int(x['sign'])==(1 if a[j]>=0 else -1)
            idx=[p for p,(_,cols,_) in enumerate(FG) if j in cols]
            scores=[sum(sq[v] for v in FG[p][1] if v!=j) for p in idx]
            p=next(v for v,q in zip(idx,scores) if q>=max(scores)-1e-10)
            assert idx[0]==int(x['first']) and p==int(x['energy'])
    # Qiskit unitaries and independent probability, grouping and randomisation checks
    U=qmat(f,t,0,0)
    mx=0.; err=0.; audits=0; fallback=0
    ex=np.load(R/'paths'/f'{seed}.npz')
    for i,c,u,v in sim.make(f,seed):
        V=qmat(f,t,i,c) if c else U
        err=max(err,abs(U-u).max(),abs(V-v).max())
        if i!=(seed+c)%len(ref(f)):continue
        key=(seed,i,c,seed%(3 if c else 10)); h=(seed+c)%(3 if c else 1)
        X=np.vstack([protocol.new_inputs(stream(key,a,1),n) for a,n in [(30,10),(40,10),(100+h,80)]])
        sig=stream(key,200,h).choice([-1.,1.],(1000,120));sig[0]=1
        for m in [20,30,40]:
            row=rr[keyid(*key),m,h];n=120-m;k=int(row['k'])
            z=X[-n:];psi=np.concatenate([z@U.T,z@V.T])
            obs=Pauli(NAMES[k]).to_matrix()
            prob=(1+np.real((psi.conj()*(psi@obs.T)).sum(1)))/2
            keep=np.array([v!='I' for v in NAMES[k]])
            up=(states[:,keep].prod(1)>0)
            nplus=np.zeros((2,n),dtype='int64')
            nplus[:,-80:]=stream(key,300,m,h).binomial(300,np.clip(prob.reshape(2,n)[:,-80:].ravel(),0,1)).reshape(2,80)
            if n>80:nplus[:,:-80]=stream(key,301,m,h).binomial(300,np.clip(prob.reshape(2,n)[:,:-80].ravel(),0,1)).reshape(2,n-80)
            for kind in ('first','energy'):
                p=int(row[kind])
                if kind=='energy' and p==int(row['first']):
                    assert row['first_digest']==row['energy_digest']
                    continue
                hist=ex[f'c{c}_{m}_{kind}']
                assert hashlib.blake2b(hist.tobytes(),digest_size=12).hexdigest()==row[kind+'_digest']
                assert np.all(hist.sum(1)==300)
                assert np.array_equal(hist[:,up].sum(1),nplus.ravel())
                amp=(mixing(p)@psi.T).T
                pp=(amp*amp.conj()).real
                mx=max(mx,float(abs(pp[:,up].sum(1)-prob).max()))
                stream2=np.random.default_rng([190618,*key,h,m,p])
                for sign,count in [(up,nplus.ravel()),(~up,300-nplus.ravel())]:
                    y=pp[:,sign].copy()
                    y/=y.sum(1)[:,None]
                    again=stream2.multinomial(count,y)
                    fallback+=int(not np.array_equal(again,hist[:,sign]))
                q,r=np.split(hist.astype(float),2)
                vals=(r-q)@matrix/300
                mu=(sig[:,m:]@vals)/n
                # Direct regularised paired t, converted to bounded squared statistics.
                var=((vals*vals).sum(0)-n*mu*mu)/(n-1)
                tsq=mu*mu/(var/n+1e-6); values=n*tsq/(n-1+tsq)
                assert rk(values.sum(1))==int(row[kind+'_J63'])
                assert rk(values[:,small].sum(1))==int(row[kind+'_J21'])
                audits+=1
    ex.close()
    assert mx<1.e-10 and err<1.e-10 and audits>=18
    return [f,seed,len(rr),len(pilot)*3,1+5*len(ref(f)),err,audits,mx,fallback]
if __name__=='__main__':
    target=R/'audit';target.mkdir(exist_ok=True)
    sched=[(f,j+i) for i in range(96) for f,j in [('chain',281700),('ladder',281900)]]
    if len(sys.argv)>1:sched=sched[:int(sys.argv[1])]
    for l,(f,s) in enumerate(sched):
        p=target/f'{s}.json'
        if p.exists() and '--force' not in sys.argv:continue
        v=check(s,f)
        p.write_text(json.dumps(v),encoding='utf8')
        if (l+1)%12==0:print(l+1,v,flush=True)
    if len(sched)==192:
        a=[json.loads((target/f'{s}.json').read_bytes()) for _,s in sched]
        with (R/'audit_summary.csv').open('w',newline='') as fd:
            w=csv.writer(fd);w.writerow('family seed ranks selections matrices max_unitary_error histogram_checks max_probability_error unequal_resampled_strata'.split());w.writerows(a)
        v=np.array([x[2:] for x in a])
        print('totals',v.sum(0),'maxima',v.max(0))
