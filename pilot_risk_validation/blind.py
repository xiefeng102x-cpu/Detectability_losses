"""Only pilot estimates and the reference gate list are accepted. No simulator or label imports."""
import numpy as np
from scipy.special import expit,softmax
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
def features(a,b,hits,names,gates):
    assert a.shape==b.shape==(40,153)
    d=b-a
    avg=d.mean(axis=0);var=d.var(axis=0,ddof=1)
    t=np.abs(avg)/np.sqrt(var/40+EPS)
    k=int(np.argmax(t));sgn=1 if avg[k]>=0 else -1
    peak=np.sort(t)[::-1]
    vshot=np.mean(2-a[:,k]**2-b[:,k]**2)/(hits[k]-1)
    share=max(0,var[k]-vshot)/max(var[k],EPS)
    ex=np.log((np.mean(d[:,k]**2)+EPS)/(vshot+EPS))
    zpeak=max(t[i] for i,p in enumerate(names) if set(p)<=set('IZ'))
    # Generic geometry. Leave winner out when scoring all support patterns.
    m,tot=mask(names,gates)
    c=1-m[:,k]
    z2=40*t*t/(39+t*t)
    best=z2[k]; z2[k]=0
    f=(tot-m[:,k])/152
    evidence=(m@z2-f*z2.sum())/np.sqrt(2*152*f*(1-f)+EPS)
    w=softmax(np.clip(evidence,-8,8))
    prior=c.mean()
    q=np.clip(c@w,1e-6,1-1e-6)
    blind=np.log(q/(1-q))-.5*best
    vals=[peak[0],peak[1],peak[0]/max(peak[1],EPS),np.sqrt((t*t).mean()),peak[4],
          np.log(hits[k]),sum(y!='I' for y in names[k]),share,ex,zpeak,np.log(abs(avg[k])+EPS),
          prior,q,q-prior,np.mean((c-prior)*evidence),np.std(evidence),evidence.max()]
    return k,sgn,dict(zip(P+G,map(float,vals)),blind=float(blind),weak=float(-best))
def score(x,lock):
    r={n:x[n] for n in ['blind','weak','prior','weighted']}
    for key,param in lock['models'].items():
        vals=np.array([x[k] for k in param['cols']])
        r[key]=float(expit(((vals-param['mu'])/param['sd'])@param['beta']+param['intercept']))
    return r
def act(r,x,lock):
    # Choose Q80 on a warning. Same flag switches from F to B in the B comparison.
    out={k:int(r[k]>=v) for k,v in lock['cut'].items()}
    out['ratio']=int(x['ratio']<1.06)
    return out
