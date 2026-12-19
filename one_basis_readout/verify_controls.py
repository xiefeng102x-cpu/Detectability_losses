"""Direct coordinate and randomisation checks for one path per change/seed, including nulls.
Separately regenerate the individual setting counts using Qiskit production of unitaries."""
from audit_states import R,D,read,stream,keyid,protocol,ref,FG,qmat,mixing,rk,states
import numpy as np
import json,csv,time,sys
from pathlib import Path
import itertools
DUMP=R/'audit_wide'
DUMP.mkdir(exist_ok=True)
# Construct all supports and projectors by explicit bit products.
sets=list(itertools.chain.from_iterable(itertools.combinations(range(6),k) for k in range(1,7)))
products=np.column_stack([np.prod(states[:,group],axis=1) for group in sets])
lab={}
idx=[]
for b,_,_ in FG:
    cur=[]
    for loc in sets:
        key=tuple((s,b[s]) for s in loc)
        if key not in lab:lab[key]=len(lab)
        cur.append(lab[key])
    idx.append(np.array(cur))
assert len(lab)==763
hits=np.bincount(np.concatenate(idx))*20
low=[v for k,v in lab.items() if len(k)<=2]
def check(f,s):
    z=R/'controls'/f'{s}.csv'
    for step in range(2400):
        if z.exists():break
        time.sleep(1)
    rows=read(z);a={(v['id'],int(v['m']),int(v['draw'])):v for v in rows}
    assert all(v['old']==v['replay'] for v in rows)
    t=json.loads((D/'parameters'/f'{s}.json').read_text())
    U=qmat(f,t,0,0);n=0
    for c in range(6):
        i=(s+c)%len(ref(f));V=U if c==0 else qmat(f,t,i,c)
        j=s%(3 if c else 10);h=(s+c)%(3 if c else 1)
        key=(s,i,c,j); uid=keyid(*key)
        basis=np.random.default_rng([190619,*key]).integers(15)
        allB=[];rand=[]
        for b,l in [(20,20),(30,10),(40,10),(100+h,80)]:
            z=protocol.new_inputs(stream(key,b,1),l)
            psi=np.concatenate([z@U.T,z@V.T])
            g=stream(key,b,2)
            q=np.zeros((2*l,763))
            for p in range(15):
                prob=np.abs((mixing(p)@psi.T).T)**2
                prob/=prob.sum(1,keepdims=True)
                q[:,idx[p]]+=g.multinomial(20,prob)@products
                if p==basis:
                    h0=np.random.default_rng([190620,*key,b]).multinomial(300,prob)@products
                    rand.append((h0[l:]-h0[:l])/300)
            allB.append((q[l:]-q[:l])/hits)
        full=np.vstack(allB);ran=np.vstack(rand)
        sig=stream(key,200,h).choice([-1.,1.],(1000,120));sig[0]=1
        for m in (0,20,30,40):
            def values(x):
                T=x[m:];k=len(T)
                return (sig[:,m:]@T)**2/((T*T).sum(axis=0)+k*(k-1)*1e-6)
            wide=values(full);random=values(ran)
            row=a[uid,m,h]
            assert int(row['random'])==basis
            for name,num in [('old',wide[:,low]),('wide',wide),('rand21',random[:,:21]),('rand63',random)]:
                assert int(row[name])==rk(num.sum(axis=1)),(s,c,m,name,num.shape)
                n+=1
    return [f,s,len(a),n]
for i in range(96):
    for f,first in [('chain',281700),('ladder',281900)]:
        s=first+i;meta=DUMP/f'{s}.json'
        if meta.exists() and '--force' not in sys.argv:continue
        a=check(f,s);meta.write_text(json.dumps(a))
        if i%12==11:print(i+1,a,flush=True)
data=[json.loads(f.read_text()) for f in sorted(DUMP.glob('*.json'))]
assert len(data)==192
with (R/'audit_wide.csv').open('w',newline='') as h:
    w=csv.writer(h);w.writerow(['family','seed','ranks_all','ranks_reconstructed']);w.writerows(data)
print(sum(t[2] for t in data),sum(t[3] for t in data))
