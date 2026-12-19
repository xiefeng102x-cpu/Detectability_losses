"""Independent paired simulation of one-setting readout. No imports from the manuscript."""
from pathlib import Path
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv,hashlib,json,itertools,time,functools
import numpy as np
r=Path(__file__).resolve().parent
d=r/'base/decision'
out=r/'paths';splits=r/'selection'
jobs=[(a,st+i) for i in range(96) for a,st in [('chain',281700),('ladder',281900)]]
gates={'chain':[(0,1),(2,3),(4,5),(1,2),(3,4)],'ladder':[(0,3),(1,4),(2,5),(0,1),(4,5),(1,2),(3,4)]}
bases='ZZZZZZ ZZXXXX ZZYYYY XXZZXX XXXXYY XXYYZZ YYZZYY YYXXZZ YYYYXX ZXZXZX ZYZYZY XZXZXZ XYXYXY YZYZYZ YXYXYX'.split()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tag(*key):return hashlib.sha256(str((181226,)+key).encode()).hexdigest()[:24]
def rng(key,*more):return np.random.default_rng([181226,*key,*more])
def load(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write(p,a):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
    tmp.replace(p)
def tensor(parts):
    ans=parts[0]
    for part in parts[1:]:ans=np.kron(ans,part)
    return ans
P={'I':np.eye(2),'X':np.array([[0,1],[1,0]]),'Y':np.array([[0,-1j],[1j,0]]),'Z':np.diag([1,-1])}
H=np.array([[1,1],[1,-1]])/np.sqrt(2)
rot={'X':H,'Y':H@np.diag([1,-1j]),'Z':P['I']}
rotators=[np.ascontiguousarray(tensor([rot[a] for a in b]).T,complex) for b in bases]
subsets=[s for w in range(1,7) for s in itertools.combinations(range(6),w)]
masks=np.array([sum(1<<(5-i) for i in s) for s in subsets])
wal=np.array([[1-2*((i&int(x)).bit_count()%2) for x in masks] for i in range(64)],float)
names=[]
for s in subsets[:21]:
    for lab in itertools.product('XYZ',repeat=len(s)):
        u=['I']*6
        for pos,c in zip(s,lab):u[pos]=c
        names.append(''.join(u))
coords=np.array([subsets.index(tuple(i for i,c in enumerate(x) if c!='I')) for x in names])
suitable=np.array([[all(y=='I' or y==z for y,z in zip(x,b)) for x in names] for b in bases])
assert (suitable.sum(1)==21).all() and suitable.sum(0).min()>0
hits=suitable.sum(0)*20
bit=np.arange(64)
def axis(a,x):
    return np.cos(x/2)*P['I']-1j*np.sin(x/2)*P[a]
@functools.lru_cache(None)
def ent(f,e,c):
    a,b=gates[f][e]
    ctrl=(bit>>(5-a))&1
    if f=='ladder':return np.diag(1-2*ctrl*((bit>>(5-b))&1))
    toggle=ctrl<<(5-b)
    cx=np.eye(64)[bit^toggle]
    if c not in [1,2,3]:return cx
    phase=np.exp(1j*[0,.2,.5,.8][c])
    return cx+((1-phase)/2)*ctrl[:,None]*(np.eye(64)-cx)
def duo(a,b,c):
    return tensor([P[c[0] if q==a else c[1] if q==b else 'I'] for q in range(6)])
def make(f,s):
    t=np.array(json.loads((d/'parameters'/f'{s}.json').read_bytes())).reshape(-1,6,2)
    def one(row,site=-1):
        return tensor([axis('Z',z)@axis('Y',y+.2*(j==site)) for j,(y,z) in enumerate(row)])
    def block(u,index=-1,c=0):
        for i,(a,b) in enumerate(gates[f]):
            u=ent(f,i,c if i==index else 0)@u
            if f=='ladder' and i==index and c in [1,2,3]:
                v=[0,.18,.38,.65][c]/2
                u=np.cos(v)*u-1j*np.sin(v)*(duo(a,b,'YZ')@u)
        return u
    pre=np.eye(64,dtype=complex)
    for row in t[:-1]:pre=block(one(row)@pre)
    core=one(t[-1])@pre
    ref=block(core)
    for i,(a,b) in enumerate(gates[f]):
        for c in range(6):
            if c==0:v=ref
            elif c<=3:v=block(core,i,c)
            elif c==4:
                z=.2 if f=='chain' else .175
                v=np.cos(z)*ref-1j*np.sin(z)*duo(a,b,'ZZ' if f=='chain' else 'XX')@ref
            elif f=='chain':v=block(one(t[-1],a)@pre)
            else:v=np.cos(.095)*ref-1j*np.sin(.095)*duo(a,b,'IX')@ref
            assert abs(v.conj().T@v-np.eye(64)).max()<1e-10
            yield i,c,ref,v
def inputs(key,b,n):
    g=rng(key,b,1)
    x=g.normal(g.choice([-.65,.65],size=(n,1)),.35,(n,6))*.5
    v=np.ones((n,1))
    for col in x.T:v=np.einsum('ij,ik->ijk',v,np.stack((np.cos(col),np.sin(col)),axis=1)).reshape(n,-1)
    return v
def stage(job):
    f,s=job
    n=tag(s)
    hist={};record=[]
    cuts=json.loads((d/'study/cutoffs.json').read_bytes())
    for m in (20,30,40):
        with np.load(d/'pilots'/f'{n}_{m}.npz') as data:
            assert list(data['names'])==names and np.array_equal(data['hits'],hits)
            for ident,arr in zip(data['ids'],data['sums']):
                hist[ident]=arr if m==20 else np.concatenate((hist[ident],arr),axis=1)
        for item in load(d/'decisions'/f'{n}_{m}.csv'):
            ident=item['id']; a,b=hist[ident]/hits
            assert len(a)==m
            z=b-a
            t=z.mean(0)/np.sqrt(z.var(0,ddof=1)/m+1e-6)
            k=int(item['k'])
            assert abs(t[k]**2-max(t*t))<1e-8
            assert (1 if t[k]>=0 else -1)==int(item['direction'])
            broad=int(float(item['structure'])>=cuts[str(m)]['structure'])
            assert broad==int(item['structure_flag'])
            valid=np.flatnonzero(suitable[:,k])
            v=t*t;v[k]=0
            e=suitable[valid]@v
            energy=valid[np.flatnonzero(e>=max(e)-1e-10)[0]]
            record.append(dict(id=ident,m=m,k=k,sign=item['direction'],warn=broad,first=valid[0],energy=energy))
    assert len(record)==75*len(gates[f])
    write(splits/f'{s}.csv',record)
    return s
def sample(key,h,m,b,ix,states):
    n=120-m
    p=abs(states@rotators[b])**2
    p/=p.sum(axis=1,keepdims=True)
    sign=wal[:,ix]>0
    mass=p[:,sign].sum(axis=1)
    plus=np.empty((2,n),int)
    for sl,track in [(slice(n-80,n),300),(slice(0,n-80),301)]:
        plus[:,sl]=rng(key,track,m,h).binomial(300,mass.reshape(2,n)[:,sl].flatten()).reshape(2,-1)
    result=np.zeros(p.shape,np.uint16)
    g=np.random.default_rng([190618,*key,h,m,int(b)])
    for keep,num in [(sign,plus.ravel()),(~sign,300-plus.ravel())]:
        part=p[:,keep]
        den=part.sum(axis=1,keepdims=True)
        assert ((den[:,0]>0)|(num==0)).all()
        empty=den[:,0]==0
        den[empty]=1
        prob=part/den
        prob[empty]=1/32
        result[:,keep]=g.multinomial(num,prob)
    assert (result.sum(1)==300).all()
    assert np.array_equal(result[:,sign].sum(1),plus.ravel())
    return result
def rank(z):return 1+np.count_nonzero(z[1:]>=z[0]-1e-12)
def tests(counts,S,ix,sgn):
    a,b=counts.reshape(2,-1,64).astype(float)
    z=(b-a)@wal
    n=len(z)
    dot=S@z
    single=rank(dot[:,ix]*sgn)
    dot*=dot
    dot/=np.sum(z*z,axis=0)+n*(n-1)*.09
    return single,rank(dot[:,:21].sum(1)),rank(dot.sum(1))
def run(job):
    f,s=job
    path=out/f'{s}.csv'
    if path.exists():return (s,'saved')
    st=time.perf_counter()
    fixed={(x['id'],int(x['m'])):x for x in load(splits/f'{s}.csv')}
    ref={(v['id'],int(v['m']),int(v['draw'])):v for v in load(d/'ledgers'/f'{f}_{s}.csv')}
    result=[]; examples={}; bad=0
    for e,c,u,v in make(f,s):
        for j in range(3 if c else 10):
            key=(s,e,c,j); ident=tag(*key)
            prefix=np.vstack([inputs(key,30,10),inputs(key,40,10)])
            for h in range(3 if c else 1):
                z=np.vstack([prefix,inputs(key,100+h,80)])
                a=z@u.T;b=z@v.T
                S=rng(key,200,h).choice([-1.,1.],(1000,120));S[0]=1
                for m in (20,30,40):
                    x=fixed[ident,m];ix=coords[int(x['k'])];sgn=int(x['sign'])
                    w=ref[ident,m,h]
                    row=dict(id=ident,seed=s,edge=e,case=c,rep=j,draw=h,m=m,**{k:x[k] for k in ('k','sign','warn','first','energy')},**{k:w[k] for k in ('F','Q','Q120','y')})
                    states=np.vstack([a[m-20:],b[m-20:]])
                    sign=np.ascontiguousarray(S[:,m:])
                    for kind in ['first','energy']:
                        if kind=='energy' and x['energy']==x['first']:
                            ranks=ranks0;digest=hash0
                        else:
                            counts=sample(key,h,m,int(x[kind]),ix,states)
                            ranks=tests(counts,sign,ix,sgn)
                            digest=hashlib.blake2b(counts.tobytes(),digest_size=12).hexdigest()
                            if kind=='first':ranks0=ranks;hash0=digest
                            if e==(s+c)%len(gates[f]) and j==s%(3 if c else 10) and h==(s+c)%(3 if c else 1):
                                examples[f'c{c}_{m}_{kind}']=counts
                        bad+=int(ranks[0]!=int(w['F']))
                        for label,value in zip(('parity','J21','J63','digest'),(*ranks,digest)):row[kind+'_'+label]=value
                    result.append(row)
    assert len(result)==len(ref)
    np.savez_compressed(out/f'{s}.npz',**examples)
    write(path,result)
    return s,len(result),bad,round(time.perf_counter()-st,2)
def main():
    out.mkdir(exist_ok=True);splits.mkdir(exist_ok=True)
    workers=int(os.getenv('READOUT_WORKERS','4'))
    joblist=jobs[:int(sys.argv[2])] if len(sys.argv)>2 else jobs
    def pool(fn,seq):
        with ProcessPoolExecutor(workers) as ex:
            fut=[ex.submit(fn,j) for j in seq]
            for i,g in enumerate(as_completed(fut),1):
                x=g.result()
                if fn==run or i%32==0:print(i,x,flush=True)
    lock=r/'setup.json'
    def hashes():
        return {p.relative_to(r).as_posix():sha(p) for p in [r/'PLAN.md',r/'simulate.py',r/'base/SHA256SUMS.txt']+sorted(splits.glob('*.csv'))}
    if sys.argv[1]=='setup':
        assert not any(out.glob('*.csv')) and len(joblist)==192
        pool(stage,joblist)
        lock.write_text(json.dumps(hashes(),indent=2),encoding='utf8')
        print('setup',sha(lock),flush=True)
    else:
        assert json.loads(lock.read_bytes())==hashes()
        pool(run,joblist)
if __name__=='__main__': main()
