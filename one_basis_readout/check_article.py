"""Independent checks for the added one-term and physical controls, no project imports.
Reconstruct circuit contrasts with integer counts and check representative rank fields
by expanding stored histograms to the eigenvalue signs directly."""
from pathlib import Path
import os,csv,hashlib,json,collections,itertools,math
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
R=Path(__file__).resolve().parent; A=R/'article'
def read(p):
    with p.open(encoding='utf8') as f:yield from csv.DictReader(f)
def compare(x,y):
    global diff,items
    e=abs(float(x)-y)
    diff=max(diff,e);items+=1
    assert e<1e-8,(x,y)
def tag(*seq):return hashlib.sha256(str((181226,*seq)).encode()).hexdigest()[:24]
# Verify closure and counts by a completely different, generator-based description.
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
        theta=np.array(json.loads((R/'base/decision/parameters'/f'{s}.json').read_bytes())).reshape(-1,6,2)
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
mats=geometry()
a={(t['family'],int(t['m']),t['metric']):t for t in read(A/'paired.csv')}
b={(t['family'],int(t['m']),t['stratum']):t for t in read(A/'strata.csv')}
xcheck=0;diff=0;items=0
wanted=set()
for j,(f,start) in enumerate([('chain',281700),('ladder',281900)],1):
    D=collections.defaultdict(lambda:np.zeros((96,5),int))
    for ix in range(96):
        s=start+ix
        extra={(u['id'],int(u['draw']),int(u['m'])):u for u in read(R/'matched'/f'{s}.csv')}
        with np.load(R/'paths'/f'{s}.npz') as ex:
            for z in read(R/'paths'/f'{s}.csv'):
                e,c,p,h,m,bb,k=[int(z[l]) for l in ['edge','case','rep','draw','m','first','k']]
                uid=tag(s,e,c,p);assert uid==z['id']
                t=extra.pop((uid,h,m))
                mask='1'*63 if c==0 else mats[f,e,c,bb]
                whole=mask.count('0')==0
                assert whole==bool(int(t['basis_blind']))
                assert int(mask[index[k]])==int(z['y'])
                if whole and m==40 and f=='chain' and c:wanted.add(uid)
                if h==(s+c)%(3 if c else 1) and p==s%(3 if c else 10) and e==(s+c)%len(gates[f]):
                    hist=ex[f'c{c}_{m}_first']
                    signs=np.array([(-1)**sum(int(q[l]) for l in parts[index[k]]) for q in [format(v,'06b') for v in range(64)]])
                    before,after=np.split(hist@signs,2)
                    sig=np.random.default_rng([181226,s,e,c,p,200,h]).choice([-1.,1.],(1000,120))
                    delta=after-before;value=abs(delta.sum())
                    assert 1+sum(abs(sig[1:,m:]@delta)>=value)==int(t['J1'])
                    xcheck+=1
                g='null' if not c else 'basis' if whole else 'parity_only' if z['y']=='1' else 'sensitive'
                D[m,g][ix]+=[1,int(z['F'])<=50,int(t['J1'])<=50,int(z['first_J21'])<=50,int(z['first_J63'])<=50]
        assert not extra
    draws=np.random.default_rng([181227,j]).multinomial(96,[1/96]*96,size=100000).astype(float)
    def verify(row,N,X,k,l,h):
        est=100*X.sum()/N.sum()
        bs=100*(draws@X)/(draws@N)
        compare(row[k],est);compare(row[l],np.percentile(bs,2.5));compare(row[h],np.percentile(bs,97.5))
    for m in (20,30,40):
        allrows=D[m,'basis']+D[m,'parity_only']+D[m,'sensitive']
        for grp in ('basis','parity_only','sensitive','all_invariant'):
            w=b[f,m,grp];z=D[m,grp] if grp!='all_invariant' else D[m,'basis']+D[m,'parity_only']
            N,F,J,L,U=z.T
            compare(w['pilots'],N.sum()/3);compare(w['total'],allrows[:,0].sum()/3)
            compare(w['share'],100*N.sum()/allrows[:,0].sum());compare(w['contribution'],100*(U-J).sum()/allrows[:,0].sum())
            for col,x in [('J1',J),('J21',L),('J63',U)]:verify(w,N,x,col,col+'lo',col+'hi')
            verify(w,N,U-J,'gain','lo','hi')
        for z,suf in [(allrows,''),(D[m,'null'],'_null')]:
            N,F,J,L,U=z.T
            metrics={'F':F,'J1':J,'first_J21':L,'first_J63':U}
            if not suf:metrics.update(test=J-F,low=L-J,higher=U-L,total=U-J,original=U-F)
            for k,v in metrics.items():verify(a[f,m,k+suf],N,v,'value','lo','hi')
assert xcheck==3456
zz=list(read(A/'diagnostic.csv'))
assert len(zz)==len({(x['id'],int(x['repeat'])) for x in zz})==17200
assert set(x['id'] for x in zz)==wanted and len(wanted)==172
assert [sum(int(x[k])<=50 for x in zz) for k in ('J1','J21','J63')]==[812,851,870]
print('Direct histogram J1 ranks',xcheck,'paired values checked',items,'max error',diff,'new diagnostic',len(zz))
