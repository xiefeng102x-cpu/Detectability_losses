"""Fixed-state contrast ledger and asymmetric readout sensitivity analysis."""
import numpy as np
import json,csv,os
from concurrent.futures import ProcessPoolExecutor
from vqe import sim,H,SEEDS,DATA,Z12,project,transpile,CouplingMap
from match import xor
from prospective import OUT

def jquantum(r,s):
    m=(r+s)/2
    a=(s-r)/2
    v,u=np.linalg.eigh(m)
    b=u.conj().T@a@u
    den=v[:,None]+v[None,:]
    l=u@np.divide(2*b,den,out=np.zeros_like(b),where=den>1e-13)@u.conj().T
    assert np.max(abs((m@l+l@m)/2-a))<1e-10
    j=np.trace(a@l).real
    _,z=np.linalg.eigh(l)
    p=np.diag(z.conj().T@r@z).real
    q=np.diag(z.conj().T@s@z).real
    assert abs(project(p,q)[2]-j)<1e-10
    return j

def rho(seed):
    source=json.loads((DATA/f'xxz_{seed}.json').read_text())
    out={}
    path=OUT/f'rho_{seed}.npz'
    if os.environ.get('STUDY_REPLAY')=='1':
        with np.load(path) as m:
            out={k:m[k] for k in m.files}
    else:
        qc=sim.build_xxz_vqe_circuit(np.array(source['theta']))
        for key,deg in [('null',1.),('compile',.99)]:
            circ=transpile(qc,basis_gates=['rz','sx','x','cx'],coupling_map=CouplingMap.from_line(4),
                           initial_layout=[0,1,2,3],optimization_level=3,approximation_degree=deg,seed_transpiler=seed)
            axes=list(circ.layout.final_index_layout())
            dm=sim.simulate_transpiled_circuit_dm(circ,.002,.01)
            out[key]=dm.reshape([2]*8).transpose(axes+[i+4 for i in axes]).reshape(16,16)
        u=sim.build_rzz_matrix(4,1,2,.55)
        out['phase']=u@out['null']@u.conj().T
        np.savez_compressed(path,**out)
    for k,r in out.items():
        assert abs(sim.apply_readout_bitflip(r.diagonal().real,4,.01)-source['prob'][k]['ZZZZ']).max()<1e-9
        if k in ('null','compile'):
            assert abs(np.trace(H@r).real-source[k]['gate'])<1e-9
    return out

def channel(a,b):
    return sim.kron_all([np.array([[1-a,b],[a,1-b]])]*4).real

def twirl(c):
    lab=np.arange(16)
    return sum(c[np.ix_(lab^i,lab^i)] for i in lab)/16

def run(seed):
    x=rho(seed)
    r=x['null']
    p=r.diagonal().real
    q=x['compile'].diagonal().real
    ledger=[]
    for k in ('compile','phase'):
        s=x[k]
        j=jquantum(r,s)
        raw=project(p,s.diagonal().real)[2]
        a,b,c,*_=project(sim.apply_readout_bitflip(p,4,.01),sim.apply_readout_bitflip(s.diagonal().real,4,.01))
        assert min(np.diff([0,a,b,c,raw,j,1]))>=-1e-10
        ledger.append([seed,k,j,raw,c,b,a])
    c0=channel(.005,.025)
    c1=channel(.015,.055)
    t0,t1=twirl(c0),twirl(c1)
    assert np.allclose(t0,channel(.015,.015)) and np.allclose(t1,channel(.035,.035))
    rows=[]
    for mode,u,v,cost in [('raw',c0,c1,1),('cross',c0,c1,2),('mask',t0,t1,1),('both',t0,t1,2)]:
        left,right,other=u@p,v@p,v@q
        if cost==2:
            left=xor(left,v[:,0])
            right=xor(right,u[:,0])
            other=xor(other,u[:,0])
        tv=.5*abs(left-right).sum()
        if mode=='both': assert tv<1e-12
        for B in (50,200,1000):
            shots=B//cost
            for rep in range(60):
                def stream(k): return np.random.default_rng([55131,seed,B,rep,k])
                def sample(dist,k): return stream(k).multinomial(shots,dist,size=80)@Z12/shots
                ref=sample(left,0)
                p0=sim.permutation_two_sample_max_t(ref,sample(right,1),stream(3))[1]
                p1=sim.permutation_two_sample_max_t(ref,sample(other,2),stream(4))[1]
                rows.append([seed,mode,160*B,shots,rep,tv,p0,p1])
    print(seed,flush=True)
    return ledger,rows

if __name__=='__main__':
    with ProcessPoolExecutor(int(os.getenv('WORKERS','2'))) as pool:
        jobs=list(pool.map(run,SEEDS))
    for i,(name,cols) in enumerate([('contrast',['seed','case','quantum','ideal_Z','noisy_Z','pairs','singles']),
                         ('asym',['seed','mode','T','shots','rep','residual_TV','null','alt'])]):
        with (OUT/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(cols)
            for job in jobs: w.writerows(job[i])

