"""Pass A. Run python -B review/audit_initial.py. Read-only inputs. No retraining or full trial replay."""
import os, sys, re, json, math, itertools as it
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy.stats import t, spearmanr
# Manuscript line map for the reviewed revision.
locmap={'main.tex:12': 'main.tex:52', 'main.tex:90': 'main.tex:129', 'main.tex:112': 'main.tex:149', 'main.tex:114': 'main.tex:151', 'main.tex:117': 'main.tex:154', 'main.tex:120': 'main.tex:157', 'main.tex:122': 'main.tex:159', 'main.tex:132': 'main.tex:167', 'main.tex:137': 'main.tex:176', 'main.tex:139': 'main.tex:178', 'main.tex:141': 'main.tex:180', 'main.tex:155': 'main.tex:196', 'main.tex:157': 'main.tex:198', 'main.tex:163': 'main.tex:202', 'main.tex:165': 'main.tex:206', 'main.tex:168': 'main.tex:209', 'main.tex:174': 'main.tex:219', 'main.tex:176': 'main.tex:222', 'main.tex:181': 'main.tex:225', 'main.tex:183': 'main.tex:227', 'main.tex:186': 'main.tex:232', 'main.tex:195': 'main.tex:242', 'main.tex:198': 'main.tex:245', 'main.tex:222': 'main.tex:267', 'main.tex:225': 'main.tex:272', 'main.tex:233': 'main.tex:278', 'main.tex:237': 'main.tex:282', 'main.tex:239': 'main.tex:287', 'main.tex:242': 'main.tex:291', 'main.tex:244': 'main.tex:293', 'main.tex:246': 'main.tex:295', 'main.tex:261': 'main.tex:311', 'main.tex:265': 'main.tex:319', 'main.tex:267': 'main.tex:321'}
R=Path(__file__).resolve().parents[1]
D=R/'data'
sys.path.insert(0,str(R/'code'))
import pilot as p
def lines(path):
    return (R/path).read_text(encoding='utf8').splitlines()
def read(path):
    return json.loads((D/path).read_text())
def load(*patterns):
    return pd.concat([pd.read_csv(file) for pattern in patterns for file in sorted(D.glob(pattern))],ignore_index=True)
M='main.tex'
S='supplement.tex'
def tbl(name):return 'tables/'+name+'.tex'
def row(name,i):return [s.strip() for s in lines(tbl(name))[i-1].rstrip('\\').split('&')]
out=[]
def ck(f,i,k,a,b,src):
    a=str(a)
    i=int(locmap.get(f+':'+str(i),':'+str(i)).split(':')[1])
    quote=lines(f)[i-1]
    if b is None: status='UNVERIFIABLE'
    else:
        if isinstance(b,str):ok=(a==b)
        else:
            step=10**(-len(a.split('.')[1])) if '.' in a else 1
            ok=abs(float(a)-float(b))<=.5*step+1e-12
        status='PASS' if ok else 'FAIL'
    out.append([f+':'+str(i),k,a,b,src,status,quote])
def series(f,i,keys,a,b,src):
    for key,x,y in zip(keys,a,b,strict=True):ck(f,i,key,x,y,src)
V='data/vqc_*.csv + data/derand_*.csv (p<=0.05)'
H='data/vqc_*.json, covers.json, derand.json + independent basis enumeration'
J='data/moments.csv (d,V,W,hits,N) + '+H
X='data/xxz_*.csv, compile, B=50'
Y='data/match_*.csv, p=0.02'
v=load('vqc_*.csv','derand_*.csv')
x=load('xxz_*.csv')
y=load('match_*.csv')
m=load('moments.csv')
assert not v.duplicated(['seed','n','N','edge','method','rep']).any()
assert not m.duplicated(['seed','n','N','edge','method']).any()
assert (v.B*v.N==80000).all()
assert (v.groupby(['n','N','seed','edge','method']).size()==5).all()
assert (v.groupby(['n','N','edge','method']).size()==60).all()
pv=v[['null','alt']].to_numpy()
assert (pv>0).all() and (pv<=1).all() and np.allclose(pv*251,np.rint(pv*251),rtol=0,atol=1e-10)
v[['null','alt']]=v[['null','alt']]<=.05
def sub(n,k,N=80):return v[(v.n==n)&(v.method==k)&(v.N==N)]
def fit(n,k,N=80):return sub(n,k,N).groupby('seed').alt.mean()
def rate(n,k,N=80):return list(sub(n,k,N)[['null','alt']].mean())
def oa(n):
    a=[''.join('ZXY'[z%3] for z in (i,j,i+j,i+2*j)) for i,j in it.product(range(3),repeat=2)]
    return a if n==4 else [''.join(c*2 for c in r)[:n] for r in a]+[(i+j)*(n//2) for i,j in it.permutations('ZXY',2)]
compact=read('covers.json')
cols=[oa(4),oa(6),oa(8),compact['6'],compact['8']]
for j,bases in enumerate(cols):
    assert all(len({(r[a],r[b]) for r in bases})==9 for a,b in it.combinations(range(len(bases[0])),2))
    for i in range(1,16):
        ck(tbl('covers'),i,['4 OA','6 fixed','8 fixed','6 compact','8 compact'][j],row('covers',i)[j+1].replace(r'\texttt{','').replace('}',''),bases[i-1] if i<=len(bases) else '--',H)
keys=['assigned','reuse','compact','fixed','shadow','hit','derand','paired']
hits={}
settings={}
for n in [6,8]:
    models=[read(f'vqc_{n}_{s}.json') for s in sorted(v.seed.unique())]
    terms=[];groups=[];idx=[]
    for w in [1,2]:
        for sites in it.combinations(range(n),w):
            for axes in it.product('XYZ',repeat=w):
                tmap=dict(zip(sites,axes))
                terms.append(''.join(tmap.get(j,'I') for j in range(n)))
                g=next((l for l,q in enumerate(groups) if all(q.get(j,c)==c for j,c in tmap.items())),len(groups))
                if g==len(groups):groups.append({})
                groups[g].update(tmap);idx.append(g)
    greedy=[''.join(q.get(j,'Z') for j in range(n)) for q in groups]
    assert all(d['greedy']==greedy and d['fixed']==oa(n) for d in models)
    der=[''.join('ZXY'[int(c)] for c in np.base_repr(z,3).zfill(n)) for z in read('derand.json')[str(n)]]
    schedules=dict(assigned=greedy,reuse=greedy,compact=compact[str(n)],fixed=oa(n),paired=oa(n),derand=der)
    for k,bases in schedules.items():
        settings[n,k]=len(set(bases))
        A=np.array([list(r) for r in bases])
        compatible=np.array([np.all((np.array(list(term))=='I')|(np.array(list(term))==A),axis=1) for term in terms])
        for N in ([80,40,20] if n==8 and k in ('fixed','paired') else [80]):
            B=80000//N
            counts=B//len(A)+(np.arange(len(A))<B%len(A))
            h=counts[idx] if k=='assigned' else compatible@counts
            assert min(h)>0
            hits[n,k,N]=dict(zip(terms,h))
    q=sub(n,'fixed')
    series(M,117,[f'{n}q '+a for a in ['fits','layers','repetitions','trials','N','B']],['12','3','5',str(300 if n==6 else 420),'80','1000'],[q.seed.nunique(),min(len(d['theta'])//(2*n) for d in models),q.rep.nunique(),len(q),q.N.min(),q.B.min()],V+' + data/vqc_*.json')
    series(S,137,[f'{n}q first seed',f'{n}q last seed'],[8100,8111],[q.seed.min(),q.seed.max()],V)
    ck(M,163,f'{n}q all Pauli terms from 3n+9 C(n,2)',3*n+9*math.comb(n,2),len(terms),H)
    ck(M,165,f'{n}q preparations',160000,2*(q.B*q.N).min(),V)
    ck(M,168,f'{n}q trial count',300 if n==6 else 420,len(q),V)
    ck(S,198,f'{n}q observations per edge',60,q.groupby('edge').size().min(),V)
    ck(S,163,f'{n}q derandomized settings with multiplicity',1000,len(der),H)
    for i,k in enumerate(keys,1):
        start=1 if n==6 else 4
        series(tbl('vqc'),i,[f'{n}q {k} {z}' for z in ['G','null','alt']],row('vqc',i)[start:start+3],[settings.get((n,k),'random'),*rate(n,k)],H+' + '+V)
    for e in range(n-1):
        i=e+1+(5 if n==8 else 0)
        series(tbl('edges'),i,['n','edge',*keys],row('edges',i),[n,f'{e}--{e+1}',*[sub(n,k).groupby('edge').alt.mean()[e] for k in keys]],V)
def diag(n,k,N=80):
    r=m[(m.n==n)&(m.method==k)&(m.N==N)].sort_values(['seed','edge'])
    h=r.observable.map(hits[n,k,N])
    assert (h==r.hits).all()
    a=r.V+r.W/h
    score=r.d.abs()/np.sqrt(a/N+1e-6)
    share=r.V/a
    assert np.allclose(score,r.score,rtol=0,atol=1e-11) and np.allclose(share,r.input_share,rtol=0,atol=1e-11)
    z=sub(n,k,N).groupby(['seed','edge']).alt.mean()
    assert z.index.equals(r.set_index(['seed','edge']).index)
    return [score.median(),share.median(),spearmanr(score,z).statistic]
def hrange(n,k):
    a=[h for term,h in hits[n,k,80].items() if term.count('I')==n-2]
    return [min(a),np.median(a),max(a)]
for i in range(1,11):
    n=6 if i<=5 else 8
    k=['assigned','reuse','fixed','compact','derand'][(i-1)%5]
    series(tbl('hits'),i,['n','method','min','median','max','S','input share','rho'],row('hits',i),[n,k,*hrange(n,k),*diag(n,k)],J+' + '+V)
for i,N in enumerate([20,40,80],1):
    r=sub(8,'fixed',N)
    series(tbl('allocation'),i,['N','B','ind null','ind alt','ind S','paired null','paired alt','paired S'],row('allocation',i),[r.N.min(),r.B.min(),*rate(8,'fixed',N),diag(8,'fixed',N)[0],*rate(8,'paired',N),diag(8,'paired',N)[0]],V+' + '+J)
def xx(k):return (x[(x.B==50)&(x.case=='compile')].set_index('seed')[k]<=.05).groupby(level=0).mean()
def drift(mode,B,col):return (y[(y.p==.02)&(y.B==B)&(y['mode']==mode)].set_index('seed')[col]<=.05).groupby(level=0).mean()
diff=[xx('parity')-xx('single'),xx('parity')-xx('hist'),drift('cross',200,'null')-drift('raw',200,'null'),drift('cross',50,'alt')-drift('known',50,'alt')]
for n in (6,8):
    diff.extend(fit(n,a)-fit(n,b) for a,b in [('reuse','assigned'),('fixed','shadow'),('fixed','derand'),('fixed','compact'),('paired','fixed')])
diff.append(fit(8,'fixed')-fit(8,'fixed',20))
C=[]
for i,d in enumerate(diff,1):
    assert d.notna().sum()==len(d)==12
    mu=d.mean()
    vals=[mu]
    for mult in (1,len(diff)):
        delta=t.ppf(1-.025/mult,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        vals.extend([mu-delta,mu+delta])
    vals += [(d>0).sum(),(d<0).sum()]
    C.append(vals)
    raw=re.findall(r'[+-]?\d+(?:\.\d+)?',' '.join(row('contrasts',i)[1:]))
    series(tbl('contrasts'),i,['mean','point low','point high','adjusted low','adjusted high','positive','negative'],raw,vals,X if i<=2 else Y if i<=4 else V)
for n,j in [(6,4),(8,9)]:
    series(M,176,[f'{n}q gain',f'{n}q low',f'{n}q high',f'{n}q positive'],['0.317','0.219','0.414','12'] if n==6 else ['0.319','0.243','0.395','12'],[*C[j][:3],C[j][5]],V)
    ck(S,215,f'{n} positive',12,C[j][5],V)
    ck(M,181,f'{n} fixed vs inverse','-0.003' if n==6 else '+0.031',C[j+1][0],V)
    assert all(z[1]<=0<=z[2] for z in C[j+1:j+4])
series(M,176,['reuse minimum','fixed minimum','derand minimum','derand unique'],[22,66,109,944],[hrange(8,k)[0] for k in ('reuse','fixed','derand')]+[settings[8,'derand']],H)
series(M,181,['fixed G','6 compact G','8 compact G'],[15,12,13],[settings[8,'fixed'],settings[6,'compact'],settings[8,'compact']],H)
r=sub(8,'fixed')
e=r.groupby('edge').alt.mean()
series(M,183,['edge minimum','index minimum','edge maximum','index maximum','fit edges','rho','positions'],['0.500',3,'0.917',0,84,'0.82',7],[e.min(),e.idxmin(),e.max(),e.idxmax(),r.groupby(['seed','edge']).ngroups,diag(8,'fixed')[2],len(e)],V+' + '+J)
series(M,195,['80 vs 20','low','high','input share 20','input share 80','paired gain','low paired','high paired'],['0.388','0.313','0.463','0.606','0.333','0.105','0.047','0.162'],[*C[14][:3],diag(8,'fixed',20)[1],diag(8,'fixed')[1],*C[13][:3]],V+' + '+J)
series(M,186,['preparations','trials','fit edges'],[160000,420,84],[2*(r.B*r.N).min(),len(r),r.groupby(['seed','edge']).ngroups],V)
series(M,174,['shots per arm','fits'],[80000,12],[(r.B*r.N).min(),r.seed.nunique()],V)
for f,i in [(M,122),(S,205)]:
    series(f,i,['fits','contrasts'],[12,15],[len(diff[0]),len(diff)],X+' + '+Y+' + '+V)
def cfg(f,i,k,a,code,pattern):
    txt='\n'.join(lines('code/'+code+'.py'))
    ck(f,i,k,a,float(re.search(pattern,txt).group(1)),'code/'+code+'.py '+pattern)
cfg(M,117,'phase',.5,'vqc',r'at_pair\(model,theta,left,(\.5)')
cfg(M,90,'ridge','0.000001','moments',r'N\+(1e-6)')
cfg(S,150,'queries',2048,'moments',r'size=(\d+)')
cfg(S,163,'epsilon',.3,'derand',r'eps=(\.3)')
cfg(S,137,'per component',60,'vqc',r'generate_dataset\(rng,(\d+)')
for i,k,a,pat in [(137,'mu',.65,r'qubits, (0.65)'),(137,'sigma',.35,r'sigma = (0.35)'),(139,'logit',4,r'logits = (4.0)'),(141,'six iterations',50,r'>= 8 else (50)'),(141,'eight iterations',25,r'maxiter = (25)'),(141,'initial SD',.4,r'init_theta = rng.normal\(0.0, (0.4)'),(177,'ridge','0.000001',r'eps: float = (1e-6)'),(181,'tie','0.000000000001',r't_obs - (1e-12)')]:
    cfg(S,i,k,a,'sim',pat)
for f,i in [(M,120),(S,179)]:
    cfg(f,i,'draws',250,'sim',r'n_perm: int = (\d+)')
cfg(M,120,'alpha',.05,'sim',r'alpha: float = (0.05)')
den=round(1/pv.min())
ck(S,181,'denominator',251,den,V)
ck(S,183,'max counts',11,math.floor(.05*den)-1,V)
ck(S,185,'level','12/251',f'{math.floor(.05*den)}/{den}',V)
P='code/pilot.py simulation, independent grouped folds and pairwise AUC + data/pilot.json'
rng=np.random.default_rng
_,a,_=p.make_data(5,500,.064,1.2,3)
b=p.add_trigger(a,p.unit(rng(202).normal(size=32)),.1,1.2)
params=rng(101).uniform(-1.2,1.2,30)
state=p.circuit(p.amp_encode(np.vstack([a,b]),5),params,5,3)
bases=p.build_settings(243,5,rng(546))
F=p.correlator_features(state,bases,500,rng(803),5)
fold=np.argsort(rng(0).permutation(1000))//200
split=(fold[:500]!=fold[500:]).sum()
series(S,222,['vectors','dimension','shift norm','layers','bases','separated pairs'],[500,32,'0.12',3,243,410],[len(a),a.shape[1],np.linalg.norm(b-a,axis=1).mean(),len(params)//10,len(bases),split],P)
cfg(S,222,'shots',500,'pilot',r'correlator_features\(state,settings,(\d+)')
cfg(S,222,'sigma',.064,'pilot',r'sigma=(\.064)')
pjson=read('pilot.json')
assert split==pjson['split_pairs']
labels=p.all_pauli_labels(5)
assert (labels==0).all(1).sum()==1 and not (labels==3).all(1).any()
for w,dim,auc in zip(range(1,6),[15,105,375,780,1023],['0.691','0.855','0.895','0.903','0.904']):
    features=F[:,(labels!=3).sum(1)<=w]
    scores=np.empty(1000)
    for te in np.array_split(rng(0).permutation(500),5):
        tr=np.setdiff1d(np.arange(500),te)
        pos,neg=features[tr+500].mean(0),features[tr].mean(0)
        ids=np.r_[te,te+500]
        scores[ids]=(features[ids]-(pos+neg)/2)@(pos-neg)
    delta=scores[500:,None]-scores[None,:500]
    value=(delta>0).mean()+.5*(delta==0).mean()
    assert value==pjson['weights'][str(w)]['paired_auc']
    series(S,224,[f'w{w} dim',f'w{w} AUC'],[dim,auc],[features.shape[1],value],P)
files=[f for f in D.glob('*.csv') if f.name!='moments.csv']
ck(S,231,'trial CSVs',72,len(files),'data/*.csv except moments.csv')
copies=R/'work/run_replay/data'
if not copies.is_dir(): copies=R.parent/'revision_qst_20261212/work/replay/data'
ck(S,231,'byte-identical replay of 72 trial files, moments and pilot','74',sum((copies/f.name).read_bytes()==f.read_bytes() for f in files+[D/'moments.csv',D/'pilot.json']) if copies.is_dir() and all((copies/f.name).is_file() for f in files+[D/'moments.csv',D/'pilot.json']) else None,'archived replay, see review/replay_checks.csv')
report=pd.DataFrame(out,columns=['location','claim','reported','recomputed','source','status','quote'])
report.to_csv(Path(__file__).with_suffix('.csv'),encoding='utf-8-sig',index=False)
print(report.status.value_counts(),len(report),len(v))
print(report.loc[report.status!='PASS'].iloc[:,:6].to_string(index=False))

