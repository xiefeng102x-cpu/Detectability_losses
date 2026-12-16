"""Independent construction of reference and candidate with Qiskit and numerical audit."""
from run import *
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator,Pauli
import pandas as pd
from scipy.stats import rankdata
def qmat(fam,theta,i,c):
    qc=QuantumCircuit(6)
    t=np.array(theta).reshape(-1,6,2)
    pair=ref(fam)[i]
    a=5-pair[1];b=5-pair[2]
    for l,row in enumerate(t):
        last=l==len(t)-1
        for j,(r,z) in enumerate(row):
            qc.ry(r+(.2 if last and c==5 and j==pair[1] and fam=='chain' else 0),5-j); qc.rz(z,5-j)
        for h,(gate,j,k) in enumerate(ref(fam)):
            if gate=='cx':
                if last and h==i and c in (1,2,3):
                    qc.h(b);qc.cp(np.pi+[.2,.5,.8][c-1],a,b);qc.h(b)
                else:qc.cx(5-j,5-k)
            else:
                qc.cz(5-j,5-k)
                if last and h==i and c in (1,2,3):
                    qc.rx(np.pi/2,a);qc.rzz([.18,.38,.65][c-1],a,b);qc.rx(-np.pi/2,a)
    if c==4:
        if fam=='chain':qc.rzz(.4,a,b)
        else:qc.rxx(.35,a,b)
    if fam=='ladder' and c==5:qc.rx(.19,b)
    return Operator(qc).data
def check_trial(k,sign,u,v,key,pilot):
    x=protocol.new_inputs(rng(key,3),80)
    states=np.vstack((x@u.T,x@v.T))
    basis=next(g for g in FG if k in g[1])
    ids,mat,probs=sim.precompute_qwc_probs(states,[basis])[0]
    mu=probs@mat[:,ids.index(k)]
    p=pauli(NAMES[k])
    assert np.max(abs(mu-((states@p.T)*states.conj()).sum(axis=1)))<1e-10
    x0,x1=np.split(rng(key,4).binomial(300,np.clip(.5+.5*mu,0,1)),2)
    a,b=np.split(sample(states,FG,153,300,rng(key,5))[0],2)
    s=rng(key,6).choice([-1.,1.],size=(1000,120));s[0]=1.
    def audit(d,g):
        n=len(d)
        avg=(g@d)/n
        var=np.maximum(0,(np.sum(d*d,axis=0)-n*avg**2)/(n-1))
        raw=avg**2/(var/n+1.e-6)
        z=n*raw/(n-1+raw)
        return raw,z
    def rnk(q):return 1+(q[1:]>=q[0]-1e-12).sum()
    fresh=b-a
    tr,z=audit(fresh,s[:,40:])
    _,allz=audit(np.vstack((pilot,fresh)),s)
    w=pilot.mean(0)**2/(pilot.var(0,ddof=1)/40+1.e-6)
    return [rnk((s[:,40:]@(x1-x0))*sign*2/300),rnk(tr.max(1)),rnk(z.sum(1)),rnk(allz.sum(1)),rnk(z@(w/(w.sum()+1e-12)))]
def one(job):
    fam,seed=job; theta=usejson(R/f'parameters/{seed}.json')
    m,t,u=setup(fam,seed,theta)
    u2=qmat(fam,theta,0,0)
    err=np.max(abs(u-u2));assert err<1e-10
    rows=list(csv.DictReader((R/'ledgers'/f'{fam}_{seed}.csv').open()))
    with np.load(folder(seed)) as h:raw=dict(zip(h['ids'],h['sums']))
    ids={x['id'] for x in rows}
    with (R/'choices.csv').open() as f:dec={d['id']:d for d in csv.DictReader(f) if d['id'] in ids}
    ps={};total=0;replayed=0
    for row in rows:
        i,c,r=[int(row[j]) for j in ['edge','case','rep']]
        uid=row['id'];k=int(dec[uid]['k'])
        if (i,c) not in ps:
            v=shift(fam,m,t,u,i,c)
            v2=qmat(fam,theta,i,c) if c else u2
            err=max(err,np.max(abs(v-v2)))
            assert err<1e-10
            ps[i,c]=v,v2@u2.conj().T
        v,w=ps[i,c]
        op=Pauli(NAMES[k]).to_matrix()
        assert int(np.max(abs(op@w-w@op))<1e-10)==int(row['y'])
        ab=raw[uid]/HITS
        pilot=ab[1]-ab[0]
        k1,sign,*_=protocol.screen(*ab,HITS,np.array([set(p)<=set('IZ') for p in NAMES]))
        assert k==k1 and sign==int(dec[uid]['sgn'])
        if i==r==0:
            got=check_trial(k,sign,u,v,(seed,i,c,r),pilot)
            exp=[int(row[n]) for n in ['F','B','Q80','Q120','soft']]
            assert got==exp,(seed,c,got,exp)
            replayed+=1
        total+=1
    return dict(seed=seed,unitaries=1+sum(c>0 for i,c in ps),max_error=float(err),labels=total,replayed=replayed)
if __name__=='__main__':
    check();assert inputs()==usejson(R/'commit.json')
    with cf.ProcessPoolExecutor(5) as pool:rows=list(pool.map(one,JOBS))
    writecsv(R/'results/verification.csv',rows)
    d=pd.DataFrame(rows);print(d.sum());print(d.max_error.max())
