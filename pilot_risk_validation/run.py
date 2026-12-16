"""Generate pilots first. Separate decision commitment and fresh-confirmation stages."""
from design import *
import concurrent.futures as cf
JOBS=[('chain',s) for s in range(261600,261640)]+[('ladder',s) for s in range(261700,261732)]
def folder(seed):return R/'pilots'/f'{sha_id(seed)}.npz'
def sha_id(*key):return hashlib.sha256(str((3012616,)+tuple(key)).encode()).hexdigest()[:24]
def experiments(fam,seed,theta):
    m,t,u=setup(fam,seed,theta)
    if theta is None:savejson(R/'parameters'/f'{seed}.json',t.tolist())
    for i in range(len(ref(fam))):
        for c in range(6):
            v=shift(fam,m,t,u,i,c)
            assert np.max(abs(v.conj().T@v-np.eye(64)))<1e-10
            for j in range(4 if c else 12):
                yield (seed,i,c,j),u,v
def rng(key,num):return np.random.default_rng([62116,*key,num])
def pilot(job):
    start=time.perf_counter()
    fam,seed=job
    dest=folder(seed)
    if dest.exists():return
    rows=[];ids=[]
    for key,u,v in experiments(fam,seed,None):
        z=protocol.new_inputs(rng(key,1),40)
        a=sample(np.vstack([z@u.T,z@v.T]),FG,153,300,rng(key,2))[0]
        rows.append(np.rint(a*HITS).astype('int16').reshape(2,40,153));ids.append(sha_id(*key))
    p=rng([seed],61).permutation(len(ids))
    stage=dest.with_suffix('.stage.npz')
    np.savez_compressed(stage,ids=np.array(ids)[p],sums=np.array(rows)[p],hits=HITS,names=NAMES,gates=ref(fam))
    stage.replace(dest)
    print('pilot',seed,len(rows),'seconds',round(time.perf_counter()-start,1),flush=True)
def paired(d,signs):
    n=len(d)
    return (signs@d)**2/((d*d).sum(0)+n*(n-1)*1e-6)
def count(q):
    return 1+int(np.count_nonzero(q[1:]>=q[0]-1e-12))
def confirmation(job):
    start=time.perf_counter()
    fam,seed=job
    dest=R/'ledgers'/f'{fam}_{seed}.csv'
    if dest.exists():return
    theta=usejson(R/'parameters'/f'{seed}.json')
    with np.load(folder(seed),allow_pickle=False) as z:
        obs=dict(zip(z['ids'],z['sums']))
    with (R/'choices.csv').open() as file:
        dec={r['id']:r for r in csv.DictReader(file) if r['id'] in obs}
    lock=usejson(R/'study/frozen.json')
    rows=[]
    for key,u,v in experiments(fam,seed,theta):
        _,i,c,j=key;uid=sha_id(*key)
        r=dec[uid]; a,b=obs[uid]/HITS
        k=int(r['k']); s=int(r['sgn'])
        assert NAMES[k]==r['pauli']
        # External comparator fixed in the original study. It sees exactly the same pilot.
        k1,s1,_,_,_,feat=protocol.screen(a,b,HITS,np.array([set(p)<=set('IZ') for p in NAMES]))
        assert (k1,s1)==(k,s)
        _,orig=protocol.predict(lock,80,feat)
        y,gap=truth(u,v,NAMES[k])
        z=protocol.new_inputs(rng(key,3),80)
        state=np.vstack([z@u.T,z@v.T])
        basis=next(o for o in FG if k in o[1])
        cols,mat,pr=sim.precompute_qwc_probs(state,[basis])[0]
        m=pr@mat[:,cols.index(k)]
        h=rng(key,4).binomial(300,np.clip((1+m)/2,0,1))
        focus=s*(h[80:]-h[:80])*2/300
        c0,c1=np.split(sample(state,FG,153,300,rng(key,5))[0],2)
        d=c1-c0
        signs=rng(key,6).choice([-1.,1.],size=(1000,120));signs[0]=1
        full=paired(np.vstack([b-a,d]),signs)
        zz=paired(d,signs[:,40:])
        t2=(b-a).mean(0)**2/((b-a).var(0,ddof=1)/40+1e-6)
        w=t2/(t2.sum()+1e-12)
        p=dict(F=count(signs[:,40:]@focus),B=count(zz.max(1)),Q80=count(zz.sum(1)),Q120=count(full.sum(1)),soft=count(zz@w))
        rows.append(dict(id=uid,family=fam,seed=seed,edge=i,case=c,rep=j,y=y,gap=gap,old_B=int(orig=='broad'),**p))
    temp=dest.with_suffix('.part')
    writecsv(temp,rows);temp.replace(dest)
    print('evaluation',seed,len(rows),'seconds',round(time.perf_counter()-start,1),flush=True)
def check():
    lock=usejson(R/'locked.json')
    assert all(sha(R/k)==v for k,v in lock['hashes'].items())
def inputs():
    return {p.relative_to(R).as_posix():sha(p) for p in [R/'locked.json',R/'choices.csv',*[folder(k) for _,k in JOBS],*[R/'parameters'/f'{k}.json' for _,k in JOBS]]}
if __name__=='__main__':
    check()
    stage=sys.argv[1];assert stage in ['pilot','commit','eval']
    for name in ['parameters','pilots','ledgers','results','logs']:(R/name).mkdir(exist_ok=True)
    if stage=='commit':
        assert not (R/'commit.json').exists() and not list((R/'ledgers').glob('*.csv'))
        savejson(R/'commit.json',inputs())
        print('committed',sha(R/'commit.json'));sys.exit()
    if stage=='eval':assert inputs()==usejson(R/'commit.json')
    if stage=='pilot':assert not (R/'commit.json').exists()
    with cf.ProcessPoolExecutor(int(os.environ.get('RISK_WORKERS',6))) as pool:
        list(pool.map(pilot if stage=='pilot' else confirmation,JOBS))
