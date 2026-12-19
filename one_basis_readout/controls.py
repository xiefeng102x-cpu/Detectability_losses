"""Exploratory matched random setting and broad all-orders comparators."""
from simulate import *
co=r/'controls';co.mkdir(exist_ok=True)
allnames=names.copy()
idx=[]
for b in bases:
    ind=[]
    for sub in subsets:
        nm=''.join(x if p in sub else 'I' for p,x in enumerate(b))
        if nm not in allnames:allnames.append(nm)
        ind.append(allnames.index(nm))
    idx.append(np.array(ind))
hit=np.bincount(np.concatenate(idx))*20
assert len(hit)==763 and np.array_equal(hit[:153],hits)
def broad(key,tag0,states):
    g=rng(key,tag0,2);n=states.shape[0]//2
    total=np.zeros((n,763))
    for rot,j in zip(rotators,idx):
        pp=abs(states@rot)**2
        pp/=pp.sum(axis=1,keepdims=True)
        h=g.multinomial(20,pp)
        total[:,j]=(total[:,j]+(h[n:]-h[:n])@wal)
    return total
def rp(z,S):
    n=len(z)
    tmp=z/np.sqrt((z*z).sum(0)+n*(n-1)*1e-6)
    gram=tmp@tmp.T
    return rank(np.einsum('ij,ij->i',S@gram,S))
def work(job):
    f,s=job
    path=co/f'{s}.csv'
    if path.exists():return s,'saved'
    start=time.perf_counter()
    prev={(x['id'],int(x['m']),int(x['draw'])):x for x in load(out/f'{s}.csv')}
    p={}
    for m in [20,30,40]:
        with np.load(d/'pilots'/f'{tag(s)}_{m}.npz') as dat:
            for ident,arr in zip(dat['ids'],dat['sums']):p[ident,m]=arr[1]-arr[0]
    records=[]
    err=0;err0=0
    for e,c,u,v in make(f,s):
        for j in range(3 if c else 10):
            key=(s,e,c,j);t=tag(*key)
            b0=int(np.random.default_rng([190619,*key]).integers(15))
            def states(tag0,n):
                z=inputs(key,tag0,n)
                return np.vstack([z@u.T,z@v.T])
            def random_setting(tag0,st):
                g=np.random.default_rng([190620,*key,tag0])
                q=abs(st@rotators[b0])**2
                q/=q.sum(1,keepdims=True)
                h=g.multinomial(300,q)
                a,b=np.split(h,2)
                return ((b-a)@wal)/300
            firstB=[];firstR=[]
            for m in (20,30,40):
                st=states(m,20 if m==20 else 10)
                z=broad(key,m,st)
                err0+=int(not np.array_equal(z[:,:153],p[t,m]))
                firstB.append(z);firstR.append(random_setting(m,st))
            for h in range(3 if c else 1):
                st=states(100+h,80)
                q=np.vstack(firstB+[broad(key,100+h,st)])/hit
                rb=np.vstack(firstR+[random_setting(100+h,st)])
                S=rng(key,200,h).choice([-1.,1.],(1000,120));S[0]=1.
                for m in (0,20,30,40):
                    sig=np.ascontiguousarray(S[:,m:])
                    qr=rp(q[m:,:153],sig)
                    if m==0:old=int(prev[t,20,h]['Q120'])
                    else:old=int(prev[t,m,h]['Q'])
                    err+=int(qr!=old)
                    records.append(dict(id=t,m=m,draw=h,random=b0,old=old,replay=qr,wide=rp(q[m:],sig),rand21=rp(rb[m:,:21],sig),rand63=rp(rb[m:],sig)))
    assert len(records)==len(prev)*4//3
    assert not err0,(s,err0)
    write(path,records)
    return s,len(records),err,err0,round(time.perf_counter()-start,2)
if __name__=='__main__':
    lock=r/'control_lock.json'
    now={f:sha(r/f) for f in ['controls.py','simulate.py','CONTROL_PLAN.md','setup.json']}
    if lock.exists():assert now==json.loads(lock.read_text())
    else:lock.write_text(json.dumps(now,indent=2))
    with ProcessPoolExecutor(int(os.getenv('CONTROL_WORKERS','5'))) as pool:
        workitems=[pool.submit(work,job) for job in jobs]
        for num,item in enumerate(as_completed(workitems),1):
            print(num,item.result(),flush=True)
