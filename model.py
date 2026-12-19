"""Unitary model, random streams and conditional sampling for the paired tests."""
from pathlib import Path
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv,hashlib,json,itertools,time,functools
import numpy as np
r=Path(__file__).resolve().parent
d=r/'records'
out=d/'paths'
jobs=[(a,st+i) for i in range(96) for a,st in [('chain',281700),('ladder',281900)]]
gates={'chain':[(0,1),(2,3),(4,5),(1,2),(3,4)],'ladder':[(0,3),(1,4),(2,5),(0,1),(4,5),(1,2),(3,4)]}
bases='ZZZZZZ ZZXXXX ZZYYYY XXZZXX XXXXYY XXYYZZ YYZZYY YYXXZZ YYYYXX ZXZXZX ZYZYZY XZXZXZ XYXYXY YZYZYZ YXYXYX'.split()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tag(*key):return hashlib.sha256(str((181226,)+key).encode()).hexdigest()[:24]
def rng(key,*more):return np.random.default_rng([181226,*key,*more])
def load(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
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
