from pathlib import Path
import sys,os,json,csv,hashlib,time
for env in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS','QISKIT_NUM_PROCS'):os.environ[env]='1'
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'code'))
import numpy as np
import sim,prospective as protocol
from vqc import sample
import blind
from functools import lru_cache
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writecsv(path,rows):
    with Path(path).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def usejson(path):return json.loads(Path(path).read_text(encoding='utf8'))
def savejson(path,obj):Path(path).write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n',encoding='utf8')
def ref(fam):
    if fam=='dev':return tuple(('cx',a,(a+1)%6) for a in range(6))
    if fam=='chain':return tuple(('cx',a,a+1) for a in (0,2,4,1,3))
    if fam=='ladder':return tuple(('cz',a,b) for a,b in [(0,3),(1,4),(2,5),(0,1),(4,5),(1,2),(3,4)])
    raise KeyError(fam)
NAMES=tuple(sim.build_w2_names(range(6),6))
FG,H=sim.build_overlapping_groups(NAMES,sim.build_overlapping_tomography_bases(6))
HITS=H*20
assert len(FG)==15 and len(NAMES)==153
def setup(fam,seed,theta=None):
    model=sim.QuantumSystem(6,4 if fam=='ladder' else 3)
    gates=ref(fam)
    ops=[]
    for gate,a,b in gates:
        if gate=='cx':op=sim.build_cnot_matrix(6,a,b)
        else:op=np.diag([1.-2*((i>>(5-a))&1)*((i>>(5-b))&1) for i in range(64)])
        ops.append(op)
    model.ring_cnots=ops
    ent=np.eye(64)
    for c in ops:ent=c@ent
    model.entangler=ent
    if fam!='ladder':
        model.entangler_perm=np.argmax(abs(ent),axis=0)
        model.entangler_inv_perm=np.argsort(model.entangler_perm)
    rng=np.random.default_rng([61216,seed])
    if theta is None:
        if fam=='dev':theta=usejson(R/'study'/f'angles_{seed}.json')
        elif fam=='chain':theta=model.train_vqc(*model.generate_dataset(rng,60),rng)
        elif fam=='ladder':theta=rng.uniform(-np.pi,np.pi,48)
    theta=np.array(theta)
    u=model.build_variational_unitary(theta)
    assert np.isfinite(theta).all() and np.max(abs(u.conj().T@u-np.eye(64)))<1e-10
    return model,theta,u
def shift(fam,model,theta,u,idx,case):
    gate,a,b=ref(fam)[idx]
    if not case:return u
    if fam=='dev':return protocol.alternative(model,theta,list(range(6)),a,protocol.CASES[case],False)
    if fam=='chain':
        if case==4:return sim.build_rzz_matrix(6,a,b,.4)@u
        if case==5:
            p=theta.copy().reshape(-1,6,2)
            p[-1,a,0]+=.2
            return model.build_variational_unitary(p.ravel())
        perturb=sim.build_approx_cnot_matrix(6,a,b,[.2,.5,.8][case-1])@model.ring_cnots[idx].conj().T
    else:
        if case==5:return sim.embed_single_qubit_op(6,b,sim.rx(.19))@u
        p=sim.embed_single_qubit_op(6,a,sim.X2 if case==4 else sim.Y2)@sim.embed_single_qubit_op(6,b,sim.X2 if case==4 else sim.Z2)
        t=[.18,.38,.65,.35][case-1]
        perturb=np.cos(t/2)*np.eye(64)-1j*np.sin(t/2)*p
        if case==4:return perturb@u
    tail=np.eye(64)
    for c in model.ring_cnots[idx+1:]:tail=c@tail
    return tail@perturb@tail.conj().T@u
@lru_cache(maxsize=160)
def pauli(lab):return sim.kron_all([sim.PAULI_MAP[c] for c in lab])
def truth(u,v,lab):
    # Evaluation only. Direct Heisenberg comparison, independent of geometric score.
    p=pauli(lab)
    gap=float(np.max(abs(u.conj().T@p@u-v.conj().T@p@v)))
    assert gap<1.e-10 or gap>1.e-8
    return int(gap<1.e-10),gap
def dev_job(seed):
    old={(int(d['edge']),d['case'],int(d['rep'])):d for d in csv.DictReader((R/'study'/f'dev_{seed}.csv').open()) if int(d['N'])==80}
    model,th,u=setup('dev',seed)
    out=[]
    for idx in [0,2,4]:
        for case in range(1,6):
            v=shift('dev',model,th,u,idx,case)
            for rep in range(6):
                def rng(k):return np.random.default_rng([70316,seed,idx,case,rep,k])
                z=protocol.new_inputs(rng(0),200)[:40]
                a,b=np.split(sample(np.vstack([z@u.T,z@v.T]),FG,153,300,rng(1))[0],2)
                k,s,x=blind.features(a,b,HITS,NAMES,ref('dev'))
                check=old[idx,protocol.CASES[case],rep]
                assert check['label']==NAMES[k] and int(check['direction'])==s and abs(float(check['peak'])-x['peak'])<1e-10
                y,gap=truth(u,v,NAMES[k])
                out.append(dict(seed=seed,idx=idx,case=case,rep=rep,selected=NAMES[k],sign=s,**x,y=y,heis=gap,F=int(float(check['focus'])<=.05),B=int(float(check['broad'])<=.05)))
    print('dev',seed,len(out),flush=True)
    return out
if __name__=='__main__':
    import concurrent.futures as cf
    lock=usejson(R/'study/frozen.json')
    for seed,val in lock['training'].items():
        raw=(R/'study'/('dev_'+seed+'.csv')).read_bytes()
        assert hashlib.sha256(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')).hexdigest()==val
    with cf.ProcessPoolExecutor(5) as pool:rows=[r for batch in pool.map(dev_job,range(12000,12016)) for r in batch]
    assert len(rows)==1440
    writecsv(R/'results/dev.csv',rows)
