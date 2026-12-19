"""Exploratory paired control on the *identical* first-compatible six-bit records.
Regenerate from seeds and check digests and all existing ranks before any analysis.
Only keep the extra one-term quadratic rank and basis-level labels."""
from simulate import *
dest=r/'matched'
def process(job):
    fam,seed=job
    old={(v['id'],int(v['m']),int(v['draw'])):v for v in load(out/f'{seed}.csv')}
    rows=[]; worst=0
    for i,c,u,v in make(fam,seed):
        # W acts on output states. Directly verify diagonality against commutation
        # with the six local Pauli axes by bit positions in the same product basis.
        W=v@u.conj().T
        basis_cache={}
        for j in range(3 if c else 10):
            key=seed,i,c,j; uid=tag(*key)
            p=np.vstack([inputs(key,30,10),inputs(key,40,10)])
            for h in range(3 if c else 1):
                full=np.vstack([p,inputs(key,100+h,80)])
                one=full@u.T;two=full@v.T
                S=rng(key,200,h).choice([-1.,1.],(1000,120));S[0]=1
                for m in [20,30,40]:
                    t=old[uid,m,h]
                    b=int(t['first']);order=coords[int(t['k'])]
                    if b not in basis_cache:
                        T=rotators[b].T
                        B=T@W@T.conj().T
                        off=np.max(abs(B-np.diag(np.diag(B))))
                        assert off<1.e-10 or off>1.e-8
                        local=[]
                        for site in range(6):
                            Pa=tensor([P[bases[b][site]] if a==site else P['I'] for a in range(6)])
                            local.append(np.max(abs(W@Pa-Pa@W))<1.e-10)
                        assert bool(off<1.e-10)==all(local)
                        basis_cache[b]=(B,int(off<1.e-10))
                    B,blind=basis_cache[b]
                    single=int(np.max(abs(B*(wal[:,order,None]-wal[None,:,order])))<1.e-10)
                    assert single==int(t['y']) and single>=blind
                    st=np.vstack([one[m-20:],two[m-20:]])
                    z=sample(key,h,m,b,order,st)
                    assert hashlib.blake2b(z.tobytes(),digest_size=12).hexdigest()==t['first_digest']
                    sig=np.ascontiguousarray(S[:,m:])
                    F,J21,J63=tests(z,sig,order,int(t['sign']))
                    assert [F,J21,J63]==[int(t[k]) for k in ('F','first_J21','first_J63')]
                    # Compute on integer success-count differences. The common
                    # normalising denominator cancels from the rank of J1.
                    idx=np.flatnonzero(wal[:,order]>0)
                    a,diff=np.split(z[:,idx].sum(1).astype(float),2)
                    x=sig@(diff-a)
                    J1=1+np.sum(np.abs(x[1:])>=abs(x[0]))
                    assert J1==rank(x*x)
                    rows.append(dict(id=uid,m=m,draw=h,J1=J1,basis_blind=blind))
    assert len(rows)==len(old)
    write(dest/f'{seed}.csv',rows)
    return seed,len(rows)
if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv('MATCH_WORKERS','4'))) as pool:
        tasks=[pool.submit(process,j) for j in jobs]
        for i,x in enumerate(as_completed(tasks),1):
            v=x.result()
            if i%12==0:print(i,v,flush=True)

