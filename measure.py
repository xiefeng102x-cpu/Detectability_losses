"""Regenerate shot counts from parameters and check identities, decisions and test ranks."""
import os,sys,hashlib,json,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import model as M
from pilot import assess
d=M.d
cuts=json.loads((d/'cutoffs.json').read_bytes())
def index(name,s,fields):
 return {(v['id'],*(int(v[k]) for k in fields)):v for v in M.load(d/name/f'{s}.csv')}
def values(row,cols):return tuple(int(row[k]) for k in cols.split())
def subset150(h,key,t,j):
 g=np.random.default_rng([191223,*key,t,j])
 rem=np.full(len(h),150); pop=rem*2
 v=np.zeros_like(h)
 for i in range(63):
    v[:,i]=g.hypergeometric(h[:,i],pop-h[:,i],rem)
    rem-=v[:,i];pop-=h[:,i]
 v[:,63]=rem
 assert (v.sum(1)==150).all() and (v<=h).all()
 return v
def project(z,n):
 return (z[n:]-z[:n])@M.wal
def calc(x,N,sig):
 v=sig@x
 return v**2/((x*x).sum(0)+len(x)*(len(x)-1)*(N*1e-3)**2)
def verify(job):
 f,s=job
 Q=index('controls',s,['m','draw'])
 P=index('paths',s,['m','draw'])
 J=index('matched',s,['m','draw'])
 Z=index('schedules',s,['draw'])
 D=index('dual',s,['draw'])
 E=np.load(d/'signals'/f'{s}.npz')['rows']
 layers=tuple(('cx' if f=='chain' else 'cz',a,b) for a,b in M.gates[f])
 nsel=nrank=0
 for edge,c,u,v in M.make(f,s):
    for rep in range(3 if c else 10):
        key=(s,edge,c,rep);uid=M.tag(*key)
        rand=int(np.random.default_rng([190619,*key]).integers(15))
        def part(t,n):
            x=M.inputs(key,t,n)
            a=np.vstack([x@u.T,x@v.T])
            def hist(b,j):
                p=abs(a@M.rotators[b])**2
                return np.random.default_rng([j,*key,t]).multinomial(300,p/p.sum(1,keepdims=True))
            h=hist(rand,190620)
            z=hist(0,191221);y=hist(4,191222)
            return (x,M.broad(key,t,a),h[n:]-h[:n],project(z,n),project(y,n),
                    project(subset150(z,key,t,0),n),project(subset150(y,key,t,1),n))
        pre=[part(m,n) for m,n in ((20,20),(30,10),(40,10))]
        A=np.vstack([block[1][:,:153] for block in pre])
        decisions=[]
        for m in [20,30,40]:
            pair=np.stack([np.zeros((m,153),dtype=int),A[:m].astype(int)])
            t,t2=assess(pair,M.hits,tuple(M.names),layers)
            k=t['k'];first=np.flatnonzero(M.suitable[:,k])
            t2[k]=0
            # Match the stipulated tolerance on unnormalised squared t statistics.
            a=A[:m]/M.hits
            g=a.mean(0)**2/(a.var(0,ddof=1)/m+1.e-6);g[k]=0
            val=M.suitable[first]@g
            energy=first[np.argmax(val>=val.max()-1.e-10)]
            decision=(k,int(t['direction']),int(t['structure']>=cuts[str(m)]['structure']),int(first[0]),int(energy))
            assert values(P[uid,m,0],'k sign warn first energy')==decision,(key,m,decision)
            nsel+=1
        for h in range(3 if c else 1):
            x,broad,rd,z,y,hz,hy=[np.vstack(w) for w in zip(*pre,part(100+h,80))]
            sig=M.rng(key,200,h).choice([-1.,1.],(1000,120));sig[0]=1.
            broad/=M.hit
            R=(rd@M.wal)/300
            T=calc(hz,150,sig)+calc(hy,150,sig)
            duo=M.rank(T.sum(1))
            assert values(D[uid,h],'D21 D63')==(M.rank(T[:,:21].sum(1)),duo)
            assert values(Z[uid,h],'Z X2 dual hist R0check')==(M.rank(calc(z,300,sig).sum(1)),M.rank(calc(y,300,sig).sum(1)),duo,M.rank(((sig@rd)**2).sum(1)),M.rp(R,sig))
            a=x[20:]@u.T;b=x[20:]@v.T
            for m in (0,20,30,40):
                S=np.ascontiguousarray(sig[:,m:])
                q=Q[uid,m,h]
                assert values(q,'random old wide rand63')==(rand,M.rp(broad[m:,:153],S),M.rp(broad[m:],S),M.rp(R[m:],S)),(key,h,m)
                if not m:continue
                path=P[uid,m,h];ix=M.coords[int(path['k'])]
                state=np.vstack([a[m-20:],b[m-20:]])
                for mode in ('first','energy'):
                    counts=M.sample(key,h,m,int(path[mode]),ix,state)
                    assert hashlib.blake2b(counts.tobytes(),digest_size=12).hexdigest()==path[mode+'_digest'],(key,m,h,mode)
                    assert M.tests(counts,S,ix,int(path['sign']))==values(path,'F '+mode+'_J21 '+mode+'_J63')
                    if mode=='first':
                        dd=counts[120-m:].astype(float)-counts[:120-m]
                        z0=S@dd;v0=(z0@M.wal)**2
                        assert int(J[uid,m,h]['J1'])==M.rank(v0[:,ix])
                        assert tuple(E[nrank])==(c,m,M.rank((z0*z0).sum(1)),M.rank(v0[:,:21].sum(1)),int(path['first_J63']))
                nrank+=1
 assert nrank==len(P)==len(E)
 return nsel,nrank,len(D)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Use standard Python without -O')
 jobs=M.jobs[:int(sys.argv[1])] if len(sys.argv)>1 else M.jobs
 total=np.zeros(3,int)
 with ProcessPoolExecutor(int(os.environ.get('MEASUREMENT_WORKERS','6'))) as pool:
    for n,x in enumerate(pool.map(verify,jobs),1):
        total+=x
        if n%12==0 or n==len(jobs):print(n,'circuits. Selections, confirmation and fixed records:',total,flush=True)
