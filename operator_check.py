"""Verify the numerical contrast aggregates and mask counts from the archived angles."""
import os,sys,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import model as src
def check(job):
    f,s=job
    g=np.random.default_rng([20261219,s])
    x=g.normal(g.choice([-.65,.65],(256,1)),.35,(256,6))/2
    a=np.ones((len(x),1))
    for h in x.T:
        a=(a[:,:,None]*np.stack([np.cos(h),np.sin(h)],axis=1)[:,None,:]).reshape(len(x),-1)
    expected=np.load(src.d/'signals'/f'{s}.npz')['eff']
    rows=[];matrices=set()
    for e,c,U,V in src.make(f,s):
        matrices.add(hashlib.sha256(V.tobytes()).hexdigest())
        if not c:continue
        y=a@U.T;z=a@V.T;R=V@U.conj().T
        for j,T in enumerate(src.rotators):
            W=T.T@R@T.conj()
            i,k=np.where(abs(W)>1e-10)
            active=np.any(src.wal[i]!=src.wal[k],axis=0)
            if not active.any():continue
            d=(abs(z@T)**2-abs(y@T)**2)@src.wal
            assert np.max(abs(d[:,~active]),initial=0)<1e-9
            h=d.mean(0)**2;l=(d*d).mean(0)
            rows.append([e,c,j,active.sum(),h[:21].sum(),h[21:].sum(),l[:21].sum(),l[21:].sum(),active[:21].sum(),active[21:].sum()])
    np.testing.assert_allclose(expected,rows,rtol=1e-9,atol=1e-12)
    return matrices,len(rows)
if __name__=='__main__':
    found=set();n=0
    with ProcessPoolExecutor(4) as pool:
        for items,num in pool.map(check,src.jobs):
            found.update(items);n+=num
    print(len(found),'distinct matrices,',n,'responsive combinations')
    assert len(found)==5760 and n==77184
