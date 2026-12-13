"""Estimate coordinate moments from independent queries without shot noise."""
import csv, json, os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from vqc import sim,DATA,SEEDS

def hits(n):
    model=sim.QuantumSystem(n)
    names=model.w2_full_names
    greedy=model.qwc_groups['w2_full']
    cover=json.loads((DATA/'covers.json').read_text())[str(n)]
    sched=np.array(json.loads((DATA/'derand.json').read_text())[str(n)])
    def count(bases,B=1000,assign=False):
        h=np.zeros(len(names),int)
        groups=greedy if assign else sim.build_overlapping_groups(names,bases)[0]
        for i,g in enumerate(groups):
            h[g[1]]+=B//len(groups)+int(i<B%len(groups))
        assert h.min()>0
        return h
    w1,w2,pairs=sim.build_shadow_pauli_tables(n)
    hd=np.bincount(np.hstack((w1[sched],w2[sched])).ravel(),minlength=len(names))
    fixed=sim.build_overlapping_tomography_bases(n)
    return {'assigned':count([],assign=True),'reuse':count([g[0].replace('I','Z') for g in greedy]),
            'fixed':count(fixed),'compact':count(cover),'derand':hd,
            'fixed40':count(fixed,2000),'fixed20':count(fixed,4000)}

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

def means(psi,ops):
    out=np.empty((len(psi),sum(len(g[1]) for g in ops)))
    idx=np.arange(psi.shape[1])
    for x,k,a in ops:
        y=(psi*psi[:,idx^x].conj())@a
        assert abs(y.imag).max()<1e-10
        out[:,k]=y.real
    return out

def run(job):
    n,seed=job
    model=sim.QuantumSystem(n)
    names=model.w2_full_names
    ops=make_map(n,names)
    rng=np.random.default_rng([93951,n,seed])
    size=2048
    x=rng.normal(rng.choice([-.65,.65],size=(size,1)),.35,size=(size,n))
    z=np.ones((size,1))
    for xi in x.T:
        z=(z[:,:,None]*np.column_stack((np.cos(xi/2),np.sin(xi/2)))[:,None,:]).reshape(size,-1)
    theta=np.array(json.loads((DATA/f'vqc_{n}_{seed}.json').read_text())['theta'])
    psi=z@model.build_variational_unitary(theta).T
    a=means(psi,ops)
    groups=sim.build_overlapping_groups(names,sim.build_overlapping_tomography_bases(n))[0]
    for ids,mat,p in sim.precompute_qwc_probs(psi[:4],groups):
        assert np.allclose(a[:4,ids],p@mat,atol=1e-12,rtol=0)
    hits_n=hits(n)
    rows=[]
    for left in range(n-1):
        b=means(z@sim.build_variational_unitary_at_pair(model,theta,left,.5).T,ops)
        d=(b-a).mean(0)
        vx=a.var(0,ddof=1)+b.var(0,ddof=1)
        vp=(b-a).var(0,ddof=1)
        w=np.maximum(0,2-(a**2+b**2).mean(0))
        for key,h in hits_n.items():
            N={'fixed20':20,'fixed40':40}.get(key,80)
            if N!=80 and n!=8: continue
            for paired in ([False,True] if key.startswith('fixed') else [False]):
                v=vp if paired else vx
                noncent=abs(d)/np.sqrt((v+w/h)/N+1e-6)
                k=noncent.argmax()
                rows.append([n,seed,left,N,'paired' if paired else ('fixed' if key.startswith('fixed') else key),
                             names[k],h[k],d[k],v[k],w[k],noncent[k],v[k]/(v[k]+w[k]/h[k])])
    print(n,seed,len(rows),flush=True)
    return rows

if __name__=='__main__':
    with ProcessPoolExecutor(int(os.getenv('WORKERS','2'))) as pool:
        with (DATA/'moments.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['n','seed','edge','N','method','observable','hits','d','V','W','score','input_share'])
            for rows in pool.map(run,[(n,s) for s in SEEDS for n in (6,8)]):
                w.writerows(rows)

