"""Construct small deterministic measurement tables by minimizing missing pair symbols."""
import numpy as np
from pathlib import Path
import numba
import json

@numba.njit
def solve(m,n,seed):
    np.random.seed(seed)
    best=10000
    record=np.zeros((m,n),np.int64)
    for restart in range(600):
        a=np.random.randint(0,3,size=(m,n))
        cnt=np.zeros((n,n,3,3),np.int64)
        for i in range(n):
            for j in range(n):
                for t in range(m):
                    cnt[i,j,a[t,i],a[t,j]]+=1
        missing=0
        for i in range(n):
            for j in range(i):
                missing+=np.sum(cnt[i,j]==0)
        for it in range(50000):
            if missing < best:
                record=a.copy()
                best=missing
                if best==0: return record,0
            row=np.random.randint(m)
            col=np.random.randint(n)
            old=a[row,col]
            new=(old+1+np.random.randint(2))%3
            delta=0
            for k in range(n):
                if k!=col:
                    z=a[row,k]
                    delta+=int(cnt[col,k,old,z]==1)-int(cnt[col,k,new,z]==0)
            temp=.48*(.09/.48)**(it/50000)
            if delta<=0 or np.random.rand()<np.exp(-delta/temp):
                for k in range(n):
                    if k!=col:
                        z=a[row,k]
                        cnt[col,k,old,z]-=1
                        cnt[col,k,new,z]+=1
                        cnt[k,col,z,old]-=1
                        cnt[k,col,z,new]+=1
                missing+=delta
                a[row,col]=new
    return record,best

if __name__=='__main__':
    out={}
    for m,n in [(12,6),(13,8)]:
        x,gap=solve(m,n,700+n)
        print(n,gap,flush=True)
        assert gap==0
        out[str(n)]=[''.join('XYZ'[el] for el in row) for row in x]
        assert all(len(set(zip(x[:,i],x[:,j])))==9 for i in range(n) for j in range(i))
    print(out)
    (Path(__file__).resolve().parents[1]/'data'/'covers.json').write_text(json.dumps(out,indent=2),encoding='utf8')

