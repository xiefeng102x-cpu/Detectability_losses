import numpy as np,collections,csv,json,itertools
from pathlib import Path
R=A=Path(__file__).resolve().parent/'records'
def read(p):
 with p.open(encoding='utf8') as f:yield from csv.DictReader(f)
gates={'chain':[(0,1),(2,3),(4,5),(1,2),(3,4)],'ladder':[(0,3),(1,4),(2,5),(0,1),(4,5),(1,2),(3,4)]}
basis='ZZZZZZ ZZXXXX ZZYYYY XXZZXX XXXXYY XXYYZZ YYZZYY YYXXZZ YYYYXX ZXZXZX ZYZYZY XZXZXZ XYXYXY YZYZYZ YXYXYX'.split()
parts=[v for n in range(1,7) for v in itertools.combinations(range(6),n)]
index=[j for j,w in enumerate(parts[:21]) for _ in range(3**len(w))]
def algebra(f,e,c,b):
    a,h=gates[f][e];res=''
    for group in parts:
        x=[int(j in group and v in 'XY') for j,v in enumerate(basis[b])]
        z=[int(j in group and v in 'ZY') for j,v in enumerate(basis[b])]
        if c==4:ok=x[a]==x[h] if f=='chain' else z[a]==z[h]
        elif c==5 and f=='ladder':ok=z[h]==0
        else:
            for j,k in reversed(gates[f] if c==5 else gates[f][e+1:]):
                if f=='chain':x[k]^=x[j];z[j]^=z[k]
                else:z[j]^=x[k];z[k]^=x[j]
            if f=='chain' and c==5:ok=(x[a]+z[a])==0
            elif f=='chain':ok=(x[a]+z[h])==0
            else:ok=(x[a]^z[a]^x[h])==0
        res+=str(int(ok))
    return res
def geometry():
    # For the stored generic Rz angles the conjugated Y axis has both X and Y support.
    for s in range(281700,281796):
        theta=np.array(json.loads((R/'parameters'/f'{s}.json').read_bytes())).reshape(-1,6,2)
        assert np.all(np.abs(np.sin(2*theta[-1,:5,1]))>1e-8)
    mats={};counts=collections.Counter()
    for w in read(A/'support.csv'):
        s,e,c,b=[int(w[z]) for z in ['seed','edge','case','basis']]
        f='chain' if s<281900 else 'ladder'
        if (f,e,c,b) not in mats:mats[f,e,c,b]=algebra(f,e,c,b)
        k=mats[f,e,c,b]
        assert k==w['mask']
        n=int(w['rank']);assert k.count('1')+1==2**(6-n)
        counts[n]+=1
    assert dict(counts)=={0:9216,1:58752,2:18432}
    print('Verified structural labels',sum(counts.values())*63,dict(counts))
    return mats
geometry()
