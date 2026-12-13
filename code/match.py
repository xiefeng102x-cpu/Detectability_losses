"""Calibrated comparisons at an equal total number of circuit preparations."""
from vqe import DATA,Z12,N,SEEDS,sim
from concurrent.futures import ProcessPoolExecutor
import json,csv,os
import numpy as np

def extra(p,q):
    assert q>=p and q<.5
    return (q-p)/(1-2*p)

def flip(p,q):
    return sim.apply_readout_bitflip(np.asarray(p),4,q)

def xor(p,e):
    z=np.arange(16)
    return np.asarray(p)[z[:,None]^z[None,:]]@e

def run(seed):
    inp=json.loads((DATA/f'xxz_{seed}.json').read_text())['prob']
    p=np.array(inp['null']['ZZZZ'])
    q=np.array(inp['compile']['ZZZZ'])
    rows=[]
    for pp in [.01,.02]:
        ref0=p
        cand0=flip(p,extra(.01,pp))
        cand1=flip(q,extra(.01,pp))
        # Marginalize the two independent calibration strings exactly.
        # Each draw from such a convolution still costs two preparations.
        e0=flip(np.eye(16)[0],.01)
        e1=flip(np.eye(16)[0],pp)
        for mode,r,a,b,cost in [('raw',ref0,cand0,cand1,1),
                                ('known',flip(ref0,extra(.01,pp)),cand0,cand1,1),
                                ('cross',xor(ref0,e1),xor(cand0,e0),xor(cand1,e0),2),
                                ('bias',xor(ref0,flip(e1,.005)),xor(cand0,e0),xor(cand1,e0),2)]:
            if mode in ('known','cross'):
                assert abs(r-a).max()<1e-12
            if mode=='cross':
                assert abs(b-flip(q,pp)).max()<1e-12
            for B in [50,200,1000]:
                s=B//cost
                assert 2*N*s*cost==2*N*B
                for rep in range(60):
                    def stream(i):
                        return np.random.default_rng([85814,seed,int(100*pp),B,rep,i])
                    def draw(dist,i):
                        return stream(i).multinomial(s,dist,size=N)@Z12/s
                    ref=draw(r,0)
                    p0=sim.permutation_two_sample_max_t(ref,draw(a,1),stream(3))[1]
                    p1=sim.permutation_two_sample_max_t(ref,draw(b,2),stream(4))[1]
                    rows.append([seed,pp,mode,B,s,rep,p0,p1])
    with (DATA/f'match_{seed}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','p','mode','B','shots','rep','null','alt'])
        w.writerows(rows)
    print('done',seed,flush=True)

if __name__=='__main__':
    with ProcessPoolExecutor(int(os.getenv('WORKERS','3'))) as pool:
        list(pool.map(run,SEEDS))

