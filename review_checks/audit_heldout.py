"""Pass A audit of prospective ledgers. Run python -B review/audit_heldout.py.
No paper report generator is called. Only the S12 Qiskit check reuses a verifier.
The archived replay, if present in the parent project, is compared, not regenerated.
"""
import os, sys, re, json, csv, hashlib, io, contextlib, math
from collections import Counter
from pathlib import Path
from itertools import permutations, product
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import pandas as pd
import numpy as np
from scipy.stats import t, norm, rankdata
from scipy.special import expit
from scipy.optimize import minimize
# Manuscript line map for the reviewed revision.
locmap={'main.tex:12': 'main.tex:52', 'main.tex:90': 'main.tex:129', 'main.tex:112': 'main.tex:149', 'main.tex:114': 'main.tex:151', 'main.tex:117': 'main.tex:154', 'main.tex:120': 'main.tex:157', 'main.tex:122': 'main.tex:159', 'main.tex:132': 'main.tex:167', 'main.tex:137': 'main.tex:176', 'main.tex:139': 'main.tex:178', 'main.tex:141': 'main.tex:180', 'main.tex:155': 'main.tex:196', 'main.tex:157': 'main.tex:198', 'main.tex:163': 'main.tex:202', 'main.tex:165': 'main.tex:206', 'main.tex:168': 'main.tex:209', 'main.tex:174': 'main.tex:219', 'main.tex:176': 'main.tex:222', 'main.tex:181': 'main.tex:225', 'main.tex:183': 'main.tex:227', 'main.tex:186': 'main.tex:232', 'main.tex:195': 'main.tex:242', 'main.tex:198': 'main.tex:245', 'main.tex:222': 'main.tex:267', 'main.tex:225': 'main.tex:272', 'main.tex:233': 'main.tex:278', 'main.tex:237': 'main.tex:282', 'main.tex:239': 'main.tex:287', 'main.tex:242': 'main.tex:291', 'main.tex:244': 'main.tex:293', 'main.tex:246': 'main.tex:295', 'main.tex:261': 'main.tex:311', 'main.tex:265': 'main.tex:319', 'main.tex:267': 'main.tex:321'}
R=Path(__file__).resolve().parents[1]
S=R/'study'
log=[]
M='main.tex'
U='supplement.tex'
L='study/{dev,test,stress}_*.csv'
F=L+' + study/frozen.json'
H=F+' + study/selection.csv'
files={}
def source(loc):
    name,num=loc.rsplit(':',1)
    if name not in files: files[name]=(R/name).read_text(encoding='utf8').splitlines()
    return files[name][int(num)-1]
def rec(loc,item,claim,val,src=L,status=None,tol=None):
    loc=loc.replace('m:',M+':').replace('s:',U+':') if loc[:2] in ('m:','s:') else loc
    loc=locmap.get(loc,loc)
    if not status:
        if isinstance(val,(int,float,np.number)):
            a=str(claim)
            if tol is None: tol=0 if '.' not in a else .5*10**(-len(a.split('.')[-1]))
            ok=abs(float(claim)-val)<=tol+1e-13
        else: ok=str(val)==str(claim)
        status='PASS' if ok else 'FAIL'
    log.append((loc,item,claim,val,src,status,source(loc)))
def group(loc,src,**kw):
    for item,(claim,value) in kw.items(): rec(loc,item,claim,value,src)
def checktable(name,key,fields,vals,src):
    path='tables/'+name+'.tex'
    for i,line in enumerate((R/path).read_text().splitlines(),1):
        if [x.strip() for x in line.split('&')[:2]]==list(map(str,key)):
            nums=re.findall(r'[+-]?\d+(?:\.\d+)?',line.split('&',2)[2])
            assert len(nums)==len(fields)==len(vals)
            for f,v,a in zip(fields,vals,nums):
                rec(f'{path}:{i}',str(key)+' '+f,a,v,src)
            return
    raise KeyError((path,key))
def stats(d,conf=.95):
    x=d.groupby(d.index).mean()
    assert len(x)==20
    m=x.mean()
    e=t.ppf((1+conf)/2,19)*x.std()/np.sqrt(20)
    return m,m-e,m+e
def ridge(data,y):
    # Independent unscaled ridge binomial likelihood and analytic score
    X=np.column_stack([np.ones(len(data)),data])
    def loss(w):
        z=X@w
        return (np.logaddexp(0,z)-z*y).sum()+.5*w[1:]@w[1:], X.T@(expit(z)-y)+np.r_[0,w[1:]]
    m=minimize(loss,np.zeros(X.shape[1]),method='BFGS',jac=True,tol=1e-9)
    assert np.max(abs(m.jac))<1e-4
    return m.x
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
lock=json.loads((S/'frozen.json').read_text())
ks={'dev':(12000,16),'test':(13000,20),'stress':(14000,20)}
shifts={'weak':'CX low','middle':'CX mid','strong':'CX high','angle':'Angle','phase':'ZZ phase'}
cases={**shifts,'clean':'Null','omit':'Omitted'}
labs={'test':'Internal','stress':'Transfer'}
pred='peak runner fifth top10 rms share hits single zpeak pred_gain logdiff'.split()
meth='full compact zonly quad focus broad thin adaptive'.split()
keys='cohort seed edge case rep N'.split()
frames=[]
for i,(k,(start,n)) in enumerate(ks.items()):
    paths=sorted(S.glob(k+'_*.csv'))
    f=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in paths],ignore_index=True)
    assert f.cohort.eq(k).all() and set(f.case)==set(cases)
    assert set(f.seed)==set(range(start,start+n)) and set(f.rep)==set(range(6))
    assert not f.duplicated(keys).any()
    loc='s:'+str(277+i)
    group(loc,L,seeds=(f'{start}-{start+n-1}',f'{f.seed.min()}-{f.seed.max()}'),
          origins=('024' if not i else '135',''.join(map(str,sorted(f.edge.unique())))),
          layers=(4 if i==2 else 3,int(np.mean([len(json.loads((S/f'angles_{j}.json').read_text()))/12 for j in f.seed.unique()]))))
    rec('m:12',k+' fits',n,len(paths))
    rec('m:233',k+' circuits',n,f.seed.nunique())
    frames.append(f)
D=pd.concat(frames,ignore_index=True)
group('s:423',L,files=(56,D.seed.nunique()),minimum_rows=(378,D.groupby('seed').size().min()),maximum_rows=(378,D.groupby('seed').size().max()),
      pilot_repeat=(1,D.groupby(keys[:-1])[pred+['label','direction']].nunique().max().max()))
group('s:421',F,validation_files=(40,D[D.cohort!='dev'].seed.nunique()),plan=(lock['plan'],sha(R/'PLAN.md')),source=(lock['source'],sha(R/'code/prospective.py')),
      development_hashes=(16,sum(sha(S/f'dev_{s}.csv')==v for s,v in lock['training'].items())))
rec('s:421','Historical timing','before validation','Local hashes verify consistency only. No independent timestamp in study.',F+' + PLAN.md','UNVERIFIABLE')
group('s:282',L,repetitions=(6,D.rep.nunique()),cases=(7,D.case.nunique()),sites=(3,D.groupby('seed').edge.nunique().min()))
group('s:286',L,pilot_size=(40,(D['T']/600-D.N).unique().item()),confirmation=('40,80,160',','.join(map(str,sorted(D.N.unique())))))
group('m:225',L,paired_inputs=(40,(D['T']/600-D.N).unique().item()),qubits=(6,D.label.str.len().min()),observables=(153,3*6+9*math.comb(6,2)))
basis=[''.join('ZXY'[j%3]*2 for j in (a,b,a+b)) for a,b in product(range(3),repeat=2)]+[(a+b)*3 for a,b in permutations('ZXY',2)]
hitmap={p:20*sum(all(a=='I' or a==b for a,b in zip(p,s)) for s in basis) for p in D.label.unique()}
group('s:293',L+' + data/covers.json',full=(15,len(basis)),compact=(12,len(json.loads((R/'data/covers.json').read_text())['6'])),zonly=(21,6+math.comb(6,2)),hits_mismatch=(0,int((D.label.map(hitmap)!=D.hits).sum())))
group('m:222','Eq. (12)',threshold=('0.66',(.4+.6/15)*1.5),exceeds_one=('True',str((.7+.3/15)*1.5>1)))
raw=D[meth].copy()
grid=raw.stack().to_numpy()*251
group('s:423',L,off_grid=(0,int(np.sum(abs(grid-np.rint(grid))>1e-10))),grid_min=(1,round(grid.min())),grid_max=(251,round(grid.max())))
D[meth]=(raw<=.05).astype(int)
D['alt']=D.case.isin(shifts)
dev=D[(D.cohort=='dev')&D.alt]
rates=dev[meth[:4]].mean()
for k,a in zip(meth,['0.678','0.663','0.578','0.722']): rec('s:295',k,a,rates[k])
rec('m:237','comparator',lock['winner'],rates.idxmax(),F)
group('s:323',F,rows=(1440,dev.groupby('N').size().min()),features=(11,len(pred)))
for n in sorted(D.N.unique()):
    train=dev[dev.N==n]
    sel=(D.N==n)&(D.cohort!='dev')
    mdl=lock['models'][str(n)]
    center=train[pred].mean()
    scale=train[pred].std(ddof=0)
    for field,v in [('center',center),('scale',scale)]:
        rec('s:323',f'{field} MaxAbsError n={n}',0,np.max(abs(v-mdl[field])),F,tol=1e-11)
    x=(train[pred]-center)/scale
    z=(D.loc[sel,pred]-center)/scale
    for m in meth[4:7]:
        base,b,c=mdl[m]
        rec('s:325',f'{m} n={n} base rate',base,train[m].mean(),F,tol=1e-12)
        w=ridge(x.to_numpy(),train[m].to_numpy())
        rec('s:325',f'{m} n={n} refit MaxAbsError',0,np.max(abs(w-np.r_[b,c])),F,tol=1e-4)
        val=expit(z.to_numpy()@c+b)
        rec('s:325',f'{m} n={n} predictions MaxAbsError',0,np.max(abs(D.loc[sel,'pr_'+m]-val)),F,tol=1e-12)
        D.loc[sel,'pr_'+m]=val
    D.loc[sel,'constant']=(train.focus.mean()-D.loc[sel,'focus'])**2
    if n==80:
        for name,cols in [('Peak only',pred[:1]),('Five summaries',pred[:5]),('Nine features',[k for k in pred if k not in ['share','pred_gain']])]:
            w=ridge(x[cols].to_numpy(),train.focus.to_numpy())
            D.loc[sel,name]=(expit(z[cols].to_numpy()@w[1:]+w[0])-D.loc[sel,'focus'])**2
D=D[D.cohort!='dev'].copy()
D['use_focus']=(D.pr_focus>=D.pr_broad).astype(int)
D['pr_select']=D[['pr_focus','pr_broad']].max(axis=1)
chosen=raw.loc[D.index,'focus'].where(D.use_focus==1,raw.loc[D.index,'broad'])
group('s:325',F,action_mismatches=(0,(D.action!=np.where(D.use_focus,'focus','broad')).sum()),p_mismatches=(0,(chosen!=raw.loc[D.index,'adaptive']).sum()))
D['adaptive']=(chosen<=.05).astype(int)
plug=norm.cdf(D.d*np.sqrt(D.N/(D.V+D.W/300+1e-6))-norm.ppf(.95))
rec('s:313','normal approximation MaxAbsError',0,np.max(abs(plug-D.naive)),L,tol=1e-12)
D['plug']=(plug-D.focus)**2
D['brier']=(D.pr_focus-D.focus)**2
D['improvement']=D.constant-D.brier
D['advantage']=D.adaptive-D.quad
D['allocation']=D.focus-D.thin
A=D[D.alt].merge(pd.read_csv(S/'selection.csv',float_precision='round_trip'),on=keys+['label'],validate='one_to_one')
assert len(A)==10800
A['Top']=A.label==A.best
A['Sign']=A.direction*A.true_gap>0
A['Same']=A.N/(40+A.N)/(A.input_share+(1-A.input_share)*A.hits/300)
A['R']=A.Same*A.retention
A['winSame']=A.Same>1
A['winR']=A.R>1
for c,v in [('paid',A.Same),('ratio',A.R),('correct',A.Sign.astype(int))]:
    rec('s:385',c+' MaxAbsError',0,np.max(abs(A[c]-v)),H,tol=1e-10)
# Exact zero by commutation, independent of floating point threshold.
# Pull Pauli through the later CX gates. For a CX offset the extra
# phase is diagonal in Z_control and X_target. For a final angle
# increment, identity at the shifted qubit commutes with any local gate.
def zero(q):
    a=q.edge
    b=(a+1)%6
    x=[p in 'XY' for p in q.label]
    z=[p in 'ZY' for p in q.label]
    if q.case=='phase': return x[a]==x[b]
    ring=list(range(6))
    if q.cohort=='stress': ring.reverse()
    if q.case!='angle': ring=ring[ring.index(a)+1:]
    for i in reversed(ring):
        j=(i+1)%6
        x[j]^=x[i]
        z[i]^=z[j]
    return not x[a] and not z[a if q.case=='angle' else b]
A['zero']=[zero(q) for q in A.itertuples()]
assert (A.zero==(A.true_gap.abs()<1e-12)).all()
A.loc[A.zero,['Same']]=np.nan
A.loc[A.zero,['retention','R']]=0.
A.loc[A.zero,'winSame']=False
I=pd.read_csv(R/'tables/intervals.csv').set_index(['cohort','T','estimand'])
J=pd.read_csv(R/'tables/heldout_by_fit.csv').set_index(['cohort','T','seed'])
B=pd.read_csv(R/'tables/reliability.csv').set_index(['cohort','N','bin'])
for (k,n),a in A.groupby(['cohort','N']):
    a=a.set_index('seed')
    label=labs[k]
    T=600*(n+40)
    key=(label,T//1000)
    d=D[(D.cohort==k)&(D.N==n)]
    null=d[d.case=='clean']
    group('m:239',F,**{str(key):(1800,len(a))})
    rec('s:358',str(key),360,len(null))
    rec('m:261',str(key)+' winner','quad',a[meth].mean().idxmax())
    for tab,df in [('prospective',a),('nulls',null)]:
        checktable(tab,key,meth,df[meth].mean(),F)
    cols='focus pr_focus brier constant plug'.split()
    y=a.focus.to_numpy()
    r=rankdata(a.pr_focus)
    auc=(r[y==1].sum()-sum(range(1,y.sum()+1)))/(y.sum()*(len(y)-y.sum()))
    checktable('forecast',key,cols+['auc','use_focus'],[*a[cols].mean(),auc,a.use_focus.mean()],F)
    cols='Top Sign retention Same R winSame winR'.split()
    checktable('selection',key,['zero']+cols,[a.zero.sum()]+[a[c].median() if c in cols[2:5] else (a[~a.zero].Sign.mean() if c=='Sign' else a[c].mean()) for c in cols],H)
    for m in ['improvement','advantage','allocation']:
        ci=stats(a[m],.975 if (k,n)==('test',80) and m!='allocation' else .95)
        for j,(c,v) in enumerate(zip(['mean','low','high'],ci)):
            rec('tables/intervals.csv:'+str(2+I.index.get_loc((k,T,m))),str(key)+' '+m+' '+c,I.loc[(k,T,m),c],v,F,tol=1e-12)
            if (k,n)==('test',80):
                line,claims={'improvement':(242,['0.085','0.072','0.097']),'advantage':(244,['-0.117','-0.142','-0.092']),'allocation':(261,['0.112','0.090','0.133'])}[m]
                rec('m:'+str(line),m+' '+c,claims[j],v,F)
    for seed,g in a.groupby(level=0):
        row=J.loc[(k,T,seed)]
        loc='tables/heldout_by_fit.csv:'+str(2+J.index.get_loc((k,T,seed)))
        rec(loc,f'{key} fit {seed} all {len(row)} means MaxAbsError',0,np.max(abs(g[row.index].mean()-row)),F,tol=1e-12)
    for i,g in a.groupby((a.pr_focus*5).astype(int)):
        line='tables/reliability.csv:'+str(2+B.index.get_loc((k,n,i)))
        vals=[len(g),g.pr_focus.mean(),g.focus.mean()]
        for c,v in zip(['count','forecast','observed'],vals):
            rec(line,f'{key} band {i} {c}',B.loc[(k,n,i),c],v,F,tol=1e-12)
        if n==80 and i in (0,4):
            stated={('test',0):(270,'0.129','0.174'),('test',4):(573,'0.936','0.928'),('stress',0):(93,'0.140','0.355'),('stress',4):(1081,'0.957','0.965')}
            for c,s,v in zip(['count','forecast','observed'],stated[k,i],vals): rec('s:343',f'{key} band {i} {c}',s,v,F)
    if n!=80: continue
    for case,g in d.groupby('case'):
        rec('s:346',label+case,360,len(g))
        checktable('families',(label,cases[case]),meth,g[meth].mean(),F)
    for case,g in a.groupby('case'):
        cols='Top Sign winSame winR allocation advantage'.split()
        checktable('strength',(label,cases[case]),['zero']+cols,[g.zero.sum()]+[g[~g.zero].Sign.mean() if c=='Sign' else g[c].mean() for c in cols],H)
    for name in ('Peak only','Five summaries','Nine features'):
        checktable('ablation',(name,label),['loss','delta','low','high'],[a[name].mean(),*stats(a[name]-a.brier)],F)
    nz=a[~a.zero]
    print(k,'zero',a.zero.sum(),'roundoff sign hits',a[a.zero].Sign.sum(),'nonzero signs',nz.Sign.sum(),len(nz),'strict Same',nz.winSame.sum(),'max noise',a[a.zero].true_gap.abs().max(),'min nonzero',nz.true_gap.abs().min())
    # The table as printed passes arithmetically above. The following use the stated physical definitions.
    rec('s:387',label+' sign agreement (nonzero gaps only)','0.895' if k=='test' else '0.964',nz.Sign.mean(),H+' + exact Pauli commutation')
    rec('m:265' if k=='test' else 's:387',label+' strict same-coordinate squared SNR improvement','0.789' if k=='test' else '0.909',nz.winSame.sum()/len(a),H+' + exact Pauli commutation')
    if k=='test':
        for loc in ('m:12','m:242'):
            group(loc,F,constant=('0.245',a.constant.mean()),brier=('0.161',a.brier.mean()))
        for loc in ('m:12','m:244'):
            group(loc,F,adaptive=('59.5',100*a.adaptive.mean()),quadratic=('71.2',100*a.quad.mean()))
        group('m:242',F,peak=('0.182',a['Peak only'].mean()),plug=('0.428',a.plug.mean()))
        g=a.groupby(level=0)
        group('m:244',F,adaptive=(1071,a.adaptive.sum()),quad=(1282,a.quad.sum()),paired=(1800,len(a)),fits=(20,((g.improvement.mean()>0)&(g.advantage.mean()<0)).sum()),nullA=('0.053',null.adaptive.mean()),nullQ=('0.042',null.quad.mean()))
        group('m:261',F,focus=('0.572',a.focus.mean()),thin=('0.460',a.thin.mean()))
        group('m:265',H,strict_gain=('78.9',100*a.winSame.mean()),ratio=('43.4',100*a.winR.mean()),retention=('0.187',a.retention.median()),defined_sign=('89.5',100*nz.Sign.mean()))
        weak=a[a.case=='weak']
        strong=a[a.case=='strong']
        angle=a[a.case=='angle']
        group('s:354',F,z=('0.706',angle.zonly.mean()),quad=('0.525',angle.quad.mean()))
        group('s:395',H,eligible=(1433,len(nz)),signs=(1283,nz.Sign.sum()))
        for win,count,rate in [(True,778,'0.979'),(False,505,'0.481')]:
            sg=nz[nz.Sign&(nz.winR==win)]
            rec('s:395','R>1='+str(win)+' n',count,len(sg),H)
            rec('s:395','R>1='+str(win)+' rate',rate,sg.focus.mean(),H)
            print('sign subset',win,len(sg),len(sg[~sg.zero]),sg[~sg.zero].focus.mean())
        group('s:405',H,weak_zero=(150,weak.zero.sum()),weak_strict_SNR=(210,(weak.winSame&~weak.zero).sum()),weak_best=('11.7',100*weak.winR.mean()),thin=('0.078',weak.allocation.mean()),policy=('-0.067',weak.advantage.mean()),strong_best=('67.8',strong.winR.mean()*100))
    else:
        group('m:246',F,constant=('0.201',a.constant.mean()),brier=('0.113',a.brier.mean()),bias=('0.049',(a.focus-a.pr_focus).mean()),adaptive=('0.829',a.adaptive.mean()),quad=('0.952',a.quad.mean()))
        rec('m:265','transfer R>1','62.1',100*a.winR.mean(),H)
rec('s:365','internal broad null 120k',29,D[(D.cohort=='test')&(D.N==160)&(D.case=='clean')].broad.sum())
for k,label in labs.items():
    for alt in ('alt','null'):
        d=D[(D.cohort==k)&(D.alt if alt=='alt' else D.case=='clean')]
        chosen=d[d.pr_select>=.8].sort_values('T').drop_duplicates(keys[:-1])
        den=len(d)//3
        abstain=den-len(chosen)
        cost=(chosen['T'].sum()+abstain*24000)/den
        checktable('recommended',(label,alt),['48','72','120','abstain','coverage','rejection'],[*[(chosen.N==n).sum() for n in (40,80,160)],abstain,len(chosen)/den,chosen.adaptive.mean()],F)
        j=(k=='stress')
        if alt=='alt':
            group('s:376',F,**{label+' n':([822,1320][j],len(chosen)),label+' hits':([745,1255][j],chosen.adaptive.sum()),label+' cost':([45293,51600][j],round(cost))})
            if not j: group('m:267',F,selected=(822,len(chosen)),abstain=(978,abstain),hit=(745,chosen.adaptive.sum()),conditional=('90.6',100*chosen.adaptive.mean()),overall=('41.4',100*chosen.adaptive.sum()/den))
        else:
            rec('s:378',label+' null n',[19,22][j],len(chosen),F)
            rec('s:378',label+' null hits',[2,1][j],chosen.adaptive.sum(),F)
archive=R.parent/'revision_predictive_20261212/work/predict_replay/study'
if (R/'work/predict_replay/study').is_dir(): archive=R/'work/predict_replay/study'
paths=[*S.glob('*.csv'),S/'frozen.json']
rec('s:427','replay file inventory',60,len(paths),'study/*.csv + frozen.json')
if archive.is_dir():
    rec('s:427','archived replay identical files',60,sum((archive/p.name).read_bytes()==p.read_bytes() for p in paths),str(archive))
else: rec('s:427','archived replay identical files',60,'replay unavailable',str(archive),'UNVERIFIABLE')
sys.path.insert(0,str(R/'code'))
try:
    from robustness import circuits
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): circuits()
    print(buf.getvalue())
    parts=buf.getvalue().split()
    rec('s:425','Qiskit comparison count',126,int(parts[2]),'code/robustness.py::circuits()')
    err=float(parts[-1])
    rec('s:425','Qiskit max absolute error','<1e-14',err,'code/robustness.py::circuits()','PASS' if err<1e-14 else 'FAIL')
except Exception as e: rec('s:425','Qiskit check',126,repr(e),'code/robustness.py','UNVERIFIABLE')
with Path(__file__).with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as out:
    w=csv.writer(out)
    w.writerow(['location','claim','reported','recomputed','source','status','quote'])
    w.writerows(log)
print(Counter(x[5] for x in log))
for x in log:
    if x[5]!='PASS': print(x[:6])
