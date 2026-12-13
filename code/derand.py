"""Conditional expectations, Huang, Kueng & Preskill (2021), Eq. 6. Run after vqc.py."""
import json,os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from vqc import sim,DATA,SEEDS,run

def design(n,B=1000,eps=.3):
    names=sim.build_w2_names(range(n),n)
    a=np.array([['ZXY'.find(c) for c in s] for s in names])
    w=(a>=0).sum(1)
    eta=eps**2/2
    v=1-np.exp(-eta)
    residual=np.log1p(-v*3.**(-w))
    h=np.zeros(len(w),int)
    out=[]
    for t in range(B):
        coeff=np.exp(-eta*h+(B-t-1)*residual)
        valid=np.ones(len(w),bool)
        u=0
        for k in range(n):
            x=coeff*3.**(-(a[:,k+1:]>=0).sum(1))
            scores=[x[valid&(a[:,k]==c)].sum() for c in range(3)]
            choice=int(np.argmax(np.round(scores,12)))
            valid&=(a[:,k]<0)|(a[:,k]==choice)
            u=3*u+choice
        h+=valid
        out.append(u)
    assert h.min()>0 and np.exp(-eta*h).sum()<=np.exp(B*residual).sum()+1e-9
    print(n,len(set(out)),h.min(),h.max(),flush=True)
    return out

if __name__=='__main__':
    if os.getenv('REPLAY')!='1':
        (DATA/'derand.json').write_text(json.dumps({n:design(n) for n in (6,8)}))
    with ProcessPoolExecutor(int(os.getenv('WORKERS','4'))) as pool:
        list(pool.map(run,[(n,seed,True) for seed in SEEDS for n in (8,6)]))

