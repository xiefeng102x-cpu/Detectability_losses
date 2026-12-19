"""Only pilot estimates and the reference gate list are accepted. No simulator or label imports."""
import numpy as np

from functools import lru_cache
EPS=1e-6
P=['peak','runner','ratio','rms','fifth','log_hits','density','share','noise_excess','zpeak','log_avg']
G=['prior','weighted','graphshift','slope','activity','gmax']
def axes(strings):
    return (np.array([[c in 'XY' for c in s] for s in strings]),np.array([[c in 'ZY' for c in s] for s in strings]))
@lru_cache(maxsize=8)
def mask(names,gates):
    # Generic 1- and 2-site Pauli rotations. All vertices at either end of the
    # final entangling block and all two-body axes immediately after each gate.
    x,z=axes(names)
    rows=[]
    def insert(a,b=None):
        def parity(i):return np.stack([z[:,i],np.logical_xor(x[:,i],z[:,i]),x[:,i]])
        if b is None:rows.extend(parity(a))
        else:rows.extend((parity(a)[:,None,:]^parity(b)[None,:,:]).reshape(9,-1))
    for a in range(6):insert(a)
    for gate,a,b in reversed(gates):
        insert(a,b)
        if gate=='cx':
            x[:,b]^=x[:,a];z[:,a]^=z[:,b]
        elif gate=='cz':
            z[:,a]^=x[:,b];z[:,b]^=x[:,a]
        else:raise ValueError(gate)
    for a in range(6):insert(a)
    m=np.asarray(rows,dtype=float)
    return m,m.sum(axis=1)
@lru_cache(maxsize=8)
def masks(names,gates):
    x,z=axes(names)
    x=x.astype(int);z=z.astype(int)
    def positions():
        out=[]
        singles=[(k,) for k in range(6)]
        for loc in singles+[g[1:] for g in reversed(gates)]+singles:
            b=np.ones(len(names),bool)
            for k in loc:
                vec=np.array([z[:,k],x[:,k]^z[:,k],x[:,k]],bool)
                b=vec if b.ndim==1 else (b[:,None,:]^vec[None,:,:]).reshape(-1,len(names))
            out.extend(b)
        return np.asarray(out,float)
    return {'local':positions(),'structure':mask(names,gates)[0], 'output':((x@z.T+z@x.T)%2).astype(float)}
def assess(sums,hits,names,gates):
    m=sums.shape[1]
    assert m in (20,30,40) and sums.shape==(2,m,153)
    a,b=sums/hits
    d=b-a
    t=d.mean(0)/np.sqrt(d.var(0,ddof=1)/m+1.e-6)
    k=int(np.argmax(abs(t)))
    ties=np.flatnonzero(abs(t*t-t[k]**2)<=1.e-10)
    if len(ties)>1:
        from fractions import Fraction
        def exact(j):
            x=sums[1,:,j].astype('int64')-sums[0,:,j]
            a=int(x.sum())**2
            return Fraction(a*1000000,(m*int(x@x)-a)*1000000+(m*int(hits[j]))**2*(m-1))
        k=int(max(ties,key=exact))
    sgn=int(1 if t[k]>=0 else -1)
    t2=t*t
    v=m*t2/(m-1+t2)
    scores={'k':k,'direction':sgn,'peak':float(abs(t[k]))}
    best=v[k];v[k]=0.
    for name,M in masks(names,gates).items():
        f=(M.sum(1)-M[:,k])/152
        e=(M@v-f*v.sum())/np.sqrt(304*f*(1-f)+1.e-6)
        w=np.exp(np.clip(e,-8,8))
        q=np.clip((1-M[:,k])@w/w.sum(),1.e-6,1-1.e-6)
        scores[name]=float(np.log(q/(1-q))-.5*best)
    return scores,t2/(t2.sum()+1.e-12)

