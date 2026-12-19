import os,sys
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import csv,hashlib
root=Path(__file__).resolve().parent
study=root/'work/Analysis/study'
sys.path.insert(0,str(study))
import simulate as src
out=root/'work/new'
out.mkdir(exist_ok=True)
par=np.array([[(-1)**((x&y).bit_count()) for y in range(1,64)] for x in range(64)],float)
def test(h,s,n,plain=False):
    d=h[120:].astype(float)-h[:120]
    if not plain:d=d@par
    a=(s@d)**2
    if not plain:a/=((d*d).sum(0)+120*119*(n*1e-3)**2)
    return a.sum(1)
def rank(v):return 1+int(sum(v[1:]>=v[0]-1e-12))
def one(job):
    f,seed=job
    name=out/f'{seed}.csv'
    if name.exists():return seed,'cached'
    refs={(x['id'],int(x['draw'])):(int(x['random']),int(x['rand63'])) for x in src.load(study/'controls'/name.name) if x['m']=='0'}
    records=[]
    for e,c,U,V in src.make(f,seed):
        for rep in range(3 if c else 10):
            key=(seed,e,c,rep)
            ident=src.tag(*key)
            def data(t,n):
                x=src.inputs(key,t,n)
                y=np.vstack([x@U.T,x@V.T])
                b=refs[ident,0][0]
                def hist(j,k,m):
                    p=abs(y@src.rotators[j])**2
                    p/=p.sum(1,keepdims=True)
                    return np.random.default_rng([k,*key,t]).multinomial(m,p).reshape(2,n,64)
                z=hist(0,191221,300)
                a=hist(4,191222,300)
                # Exact multivariate hypergeometric thinning of each 300-shot histogram
                # supplies a uniform 150-shot subset of each arm without changing its law.
                def thin(v,j):
                    g=np.random.default_rng([191223,*key,t,j])
                    # numpy hypergeometric API with batched rows via sequential bin draws
                    v=v.reshape(-1,64)
                    rem=np.full(len(v),150)
                    total=np.full(len(v),300)
                    w=np.zeros_like(v)
                    for col in range(63):
                        w[:,col]=g.hypergeometric(v[:,col],total-v[:,col],rem)
                        rem-=w[:,col]
                        total-=v[:,col]
                    w[:,63]=rem
                    assert np.all(w<=v) and np.all(w.sum(1)==150)
                    return w.reshape(2,n,64)
                return [z,a,thin(z,0),thin(a,1),hist(b,190620,300)]
            pre=[data(20,20),data(30,10),data(40,10)]
            for h in range(3 if c else 1):
                s=src.rng(key,200,h).choice([-1.,1.],(1000,120));s[0]=1
                z,a,zh,ah,r=[np.concatenate(v,axis=1).reshape(240,64) for v in zip(*pre,data(100+h,80))]
                r0=rank(test(r,s,300))
                assert r0==refs[ident,h][1],(key,h,r0,refs[ident,h])
                records.append([ident,h,rank(test(z,s,300)),rank(test(a,s,300)),rank(test(zh,s,150)+test(ah,s,150)),rank(test(r,s,300,True)),r0])
    assert len(records)==len(refs)
    with name.with_suffix('.tmp').open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow('id draw Z X2 dual hist R0check'.split());w.writerows(records)
    name.with_suffix('.tmp').replace(name)
    return seed,len(records)
if __name__=='__main__':
    print(hashlib.sha256((root/'review/challenge_plan.md').read_bytes()).hexdigest(),flush=True)
    assert src.bases[0]=='ZZZZZZ' and src.bases[4]=='XXXXYY'
    with ProcessPoolExecutor(5) as pool:
        for idx,z in enumerate(pool.map(one,src.jobs),1):
            if idx%8==0 or idx==1:print(idx,z,flush=True)
