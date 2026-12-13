"""Fresh nested simulation. Run with Python -B and one BLAS thread per worker."""
from pathlib import Path
import json, os, csv, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sim

DATA=Path(__file__).resolve().parents[1]/'data'
SEEDS=range(8100,8112)
REPS=5

def paired(a,b,rng):
    d=a-b
    n=len(d)
    signs=rng.choice([-1.,1.],size=(250,n))
    means=np.vstack((d.mean(0),signs@d/n))
    variances=np.maximum(0,((d*d).sum(0)-n*means**2)/(n-1))
    stats=np.max(np.abs(means)/np.sqrt(variances/n+1e-6),axis=1)
    return (1+np.sum(stats[1:]>=stats[0]-1e-12))/251

def sample(state,groups,d,B,rng,assigned=None):
    means=np.zeros((len(state),d))
    hits=np.zeros(d,int)
    sel=np.zeros_like(means)
    for j,(ids,mat,p) in enumerate(sim.precompute_qwc_probs(state,groups)):
        s=B//len(groups)+int(j<B%len(groups))
        est=rng.multinomial(s,p)@mat
        means[:,ids]+=est
        hits[ids]+=s
        if assigned is not None:
            take=assigned[j][1]
            sel[:,take]=est[:,[ids.index(i) for i in take]]/s
    assert hits.min()>0
    return means/hits,sel

def run(job):
    n,seed=job[:2]
    deterministic=len(job)==3
    if deterministic:
        sched=np.array(json.loads((DATA/'derand.json').read_text())[str(n)],np.int64)
    start=time.perf_counter()
    model=sim.QuantumSystem(n,3)
    names=model.w2_full_names
    greedy=model.qwc_groups['w2_full']
    gbases=[g[0].replace('I','Z') for g in greedy]
    compact=json.loads((DATA/'covers.json').read_text())[str(n)]
    fixed=sim.build_overlapping_tomography_bases(n)
    fg,gg,cg=[sim.build_overlapping_groups(names,b)[0] for b in (fixed,gbases,compact)]
    tables=sim.build_shadow_pauli_tables(n)
    rng=np.random.default_rng([seed,n])
    x,y=model.generate_dataset(rng,60)
    path=DATA/f'vqc_{n}_{seed}.json'
    if deterministic or os.environ.get('REPLAY')=='1':
        theta=np.array(json.loads(path.read_text())['theta'])
    else:
        theta=model.train_vqc(x,y,rng)
    u=model.build_variational_unitary(theta)
    assert np.allclose(u,sim.build_variational_unitary_at_pair(model,theta,0,0.))
    if not deterministic:
        with path.open('w') as f:
            json.dump(dict(n=n,seed=seed,theta=theta.tolist(),greedy=gbases,fixed=fixed),f,indent=2)
    rows=[]
    for left in range(n-1):
        v=sim.build_variational_unitary_at_pair(model,theta,left,.5)
        for rep in range(REPS):
            for N in ([80,40,20] if n==8 and not deterministic else [80]):
                B=80000//N
                key=[48135,n,seed,left,rep,N]
                def stream(i):
                    return np.random.default_rng(key+[i])
                rng=stream(0)
                x=rng.normal(rng.choice([-.65,.65],size=(2*N,1)),.35,size=(2*N,n))
                z=np.ones((2*N,1))
                for xi in x.T:
                    z=(z[:,:,None]*np.column_stack((np.cos(xi/2),np.sin(xi/2)))[:,None,:]).reshape(2*N,-1)
                if rep==0:
                    assert np.allclose(z[:2],model.encode_batch(x[:2]))
                state=np.vstack((z@u.T,z[N:]@v.T))
                def test(name,arr,match=False):
                    a,b,c=np.split(arr,3)
                    fn=paired if match else lambda x,y,r: sim.permutation_two_sample_max_t(x,y,r)[1]
                    p0=fn(a,b,stream(21))
                    p1=fn(a,c,stream(22))
                    rows.append([n,seed,left,rep,N,B,name,p0,p1])
                if deterministic:
                    off=10000000+((((n*20+seed-8100)*8+left)*REPS+rep)*240)
                    seeds=((off+np.arange(240,dtype=np.int64))*2654435761)%(2**31)
                    _,norm=sim.sample_shadow_onthefly_numba(np.ascontiguousarray(state.real),
                            np.ascontiguousarray(state.imag),*tables,B,seeds,sched)
                    test('derand',norm)
                    continue
                F,_=sample(np.vstack((state,state[N:2*N])),fg,len(names),B,stream(1))
                test('fixed',F[:3*N])
                test('paired',np.vstack((F[3*N:],F[N:3*N])),True)
                if N!=80: continue
                reuse,sel=sample(state,gg,len(names),B,stream(2),greedy)
                test('assigned',sel)
                test('reuse',reuse)
                test('compact',sample(state,cg,len(names),B,stream(3))[0])
                off=((((n*20+seed-8100)*8+left)*REPS+rep)*240)
                seeds=((off+np.arange(240,dtype=np.int64))*2654435761)%(2**31)
                sh,normalized=sim.sample_shadow_onthefly_numba(
                    np.ascontiguousarray(state.real),np.ascontiguousarray(state.imag),*tables,B,seeds)
                test('shadow',sh)
                test('hit',normalized)
    prefix='derand' if deterministic else 'vqc'
    with (DATA/f'{prefix}_{n}_{seed}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['n','seed','edge','rep','N','B','method','null','alt'])
        w.writerows(rows)
    print('done',n,seed,len(rows),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(int(os.getenv('WORKERS','4'))) as pool:
        list(pool.map(run,[(n,seed) for seed in SEEDS for n in (8,6)]))

