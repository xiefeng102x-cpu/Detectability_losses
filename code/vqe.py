"""XXZ compilation, diagonal perturbation and readout stress experiments."""
from pathlib import Path
import csv, json, os, time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
import sim

DATA=Path(__file__).resolve().parents[1]/'data'
SEEDS=range(9100,9112)
REPS=60
N=80
H,_=sim.build_heisenberg_xxz_hamiltonian(4,1.,1.5,.2)
E0=float(np.linalg.eigvalsh(H)[0])
Z=1-2*((np.arange(16)[:,None]>>np.arange(3,-1,-1))&1)
ZZ=np.column_stack([Z[:,a]*Z[:,b] for a,b in combinations(range(4),2)])
Z12=np.column_stack([Z,ZZ])
pair=np.sum(Z[:,:-1]*Z[:,1:],axis=1)
values=[pair,pair,1.5*pair+.2*Z.sum(axis=1)]
oa=sim.build_overlapping_tomography_bases(4)
names=sim.build_w2_names(range(4),4)
groups,_=sim.build_overlapping_groups(names,oa)
bases=list(dict.fromkeys(['XXXX','YYYY','ZZZZ']+oa))
rot={s:sim.kron_all([{'X':sim.H2,'Y':sim.HS_DAG2,'Z':sim.I2}[c] for c in s]) for s in bases}

def project(p,q):
    m=(p+q)/2
    h=np.divide(q-p,p+q,out=np.zeros_like(q),where=(m>0))
    def projection(f):
        g=f-m@f
        d=(q-p)@f
        beta=np.linalg.pinv(g.T@(m[:,None]*g))@d/2
        return float(np.dot(m,(g@beta)**2))
    x=[projection(f) for f in (Z,Z12,np.eye(16))]
    assert np.isclose(x[2],m@(h*h),atol=1e-12) and min(np.diff(x))>=-1e-12
    return x+[float(.5*abs(q-p).sum()),float(np.sqrt(q*p).sum())]

def probs(dm,ro=.01):
    return {b:sim.apply_readout_bitflip(np.diag(r@dm@r.conj().T).real,4,ro) for b,r in rot.items()}

def prepare(seed):
    def state(qc):
        return sim.qiskit_state_to_big_endian(Statevector.from_instruction(qc).data,4)
    def loss(theta):
        psi=state(sim.build_xxz_vqe_circuit(theta))
        return float(np.vdot(psi,H@psi).real)
    path=DATA/f'xxz_{seed}.json'
    if os.environ.get('REPLAY')=='1':
        data=json.loads(path.read_text())
        return {k:{b:np.array(p) for b,p in v.items()} for k,v in data['prob'].items()}
    res=minimize(loss,np.random.default_rng(seed).normal(0,.4,34),
                 method='L-BFGS-B',options={'maxiter':100})
    qc=sim.build_xxz_vqe_circuit(res.x)
    data=dict(seed=seed,theta=res.x.tolist(),converged=bool(res.success),E0=E0,optimum=float(res.fun))
    rho={}
    dist={}
    for key,deg in [('null',1.),('compile',.99)]:
        circ=transpile(qc,basis_gates=['rz','sx','x','cx'],coupling_map=CouplingMap.from_line(4),
                       initial_layout=[0,1,2,3],optimization_level=3,approximation_degree=deg,seed_transpiler=seed)
        axes=list(circ.layout.final_index_layout())
        def logical(a):
            return a.reshape([2]*8).transpose(axes+[i+4 for i in axes]).reshape(16,16)
        psi=state(circ)
        ideal=sim.simulate_transpiled_circuit_dm(circ,0,0)
        assert np.allclose(ideal,np.outer(psi,psi.conj()),atol=1e-10,rtol=0)
        ideal=logical(ideal)
        target=state(qc)
        fidelity=float(np.vdot(target,ideal@target).real)
        discrepancy=float(abs(ideal-np.outer(target,target.conj())).max())
        print("vs ansatz",seed,key,axes,discrepancy,fidelity,flush=True)
        dm=logical(sim.simulate_transpiled_circuit_dm(circ,.002,.01))
        assert np.linalg.eigvalsh(dm)[0]>-1e-10 and abs(np.trace(dm)-1)<1e-10
        rho[key]=dm
        dist[key]=probs(dm)
        E=float(np.trace(dm@H).real)
        assert np.isclose(sum(probs(dm,0)[b]@v for b,v in zip(bases,values)),E)
        data[key]=dict(cx=int(circ.count_ops()['cx']),gates=dict(circ.count_ops()),axes=axes,
                       fidelity=fidelity,max_error=discrepancy,
                       ideal=float(np.trace(ideal@H).real),gate=E,
                       measured=float(sum(dist[key][b]@v for b,v in zip(bases,values))))
    U=sim.build_rzz_matrix(4,1,2,.55)
    dist['phase']=probs(U@rho['null']@U.conj().T)
    assert np.allclose(dist['phase']['ZZZZ'],dist['null']['ZZZZ'],atol=1e-13,rtol=0)
    dist['drift']=probs(rho['null'],.02)
    data['project']={k:{b:project(dist['null'][b],v[b]) for b in bases} for k,v in dist.items()}
    data['prob']={k:{b:p.tolist() for b,p in v.items()} for k,v in dist.items()}
    path.write_text(json.dumps(data,indent=2))
    return dist

def sample(p,B,rng,score):
    z=rng.multinomial(B,p['ZZZZ'],size=N)/B
    ans=dict(single=z@Z,parity=z@Z12,hist=z,oracle=(z@score)[:,None])
    alloc=[B//3,B//3,B-2*(B//3)]
    e=sum(rng.multinomial(s,p[b],size=N)@v/s for b,v,s in zip(bases,values,alloc))
    ans['energy']=e[:,None]
    obs=np.zeros((N,len(names)))
    hits=np.zeros(len(names))
    for j,(b,ids,mat) in enumerate(groups):
        s=B//9+int(j<B%9)
        obs[:,ids]+=rng.multinomial(s,p[b],size=N)@mat
        hits[ids]+=s
    ans['oa']=obs/hits
    return ans

def run(seed):
    t=time.perf_counter()
    dist=prepare(seed)
    # Fixed before sampling. This diagnostic assumes both simple hypotheses are known.
    p,q=dist['null']['ZZZZ'],dist['compile']['ZZZZ']
    h=(q-p)/(p+q)
    if np.max(abs(h))>1e-12:
        h/=np.max(abs(h))
    else:
        h[:]=0
    rows=[]
    for B in (50,200,1000):
        for rep in range(REPS):
            def stream(i): return np.random.default_rng([15171,seed,B,rep,i])
            ref=sample(dist['null'],B,stream(0),h)
            for i,(key,pr) in enumerate(dist.items(),1):
                other=sample(pr,B,stream(i),h)
                row=[seed,B,rep,key]
                for k in ref:
                    row.append(sim.permutation_two_sample_max_t(ref[k],other[k],stream(10+i))[1])
                rows.append(row)
    with (DATA/f'xxz_{seed}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','B','rep','case']+list(ref))
        w.writerows(rows)
    print('done',seed,len(rows),round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(int(os.getenv('WORKERS','2'))) as pool:
        list(pool.map(run,SEEDS))

