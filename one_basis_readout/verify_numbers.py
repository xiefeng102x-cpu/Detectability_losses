"""Second calculation from integer sums, without importing simulation or primary analysis.
Quantiles are interpolated from order statistics on whole-circuit bootstrap hit totals."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from collections import defaultdict
from pathlib import Path
import csv,json,hashlib,math
import numpy as np
r=Path(__file__).resolve().parent
d=r/'base/decision';o=r/'results'
def read(p):
    with p.open(encoding='utf8') as f:
        yield from csv.DictReader(f)
def results(file,k):
    return {(x['family'],int(x['m']),x[k]):x for x in read(o/(file+'.csv'))}
bounds=results('bounds','set');act=results('actions','rule');loss=results('loss','action')
steps={(x['family'],x['action']):x for x in read(o/'reversals.csv')}
filters=json.loads((d/'study/cutoffs.json').read_text())
mismatch=0;checked=0
def check(ref,fields,vals):
    global mismatch,checked
    assert len(fields.split())==len(vals)
    for f,v in zip(fields.split(),vals):
        err=abs(float(ref[f])-v);mismatch=max(err,mismatch)
        assert err<1e-8,(ref,f,v)
        checked+=1
def qs(a,level):
    h=(len(a)-1)*level;k=int(h);v=np.partition(a,[k,k+1])
    return v[k]+(v[k+1]-v[k])*(h-k)
for j,(f,s0,edges) in enumerate([('chain',281700,5),('ladder',281900,7)],1):
    z=np.random.default_rng([181227,j]).multinomial(96,np.full(96,1/96),100000)
    numeric=defaultdict(lambda:np.zeros(96,dtype=np.int64))
    keys=['F','first_J21','first_J63','energy_J21','energy_J63']
    for idx in range(96):
        s=s0+idx
        token=hashlib.sha256(str((181226,s)).encode()).hexdigest()[:24]
        warn={(u['id'],m):float(u['structure'])>=filters[str(m)]['structure'] for m in [20,30,40] for u in read(d/'decisions'/f'{token}_{m}.csv')}
        old={(t['id'],int(t['m']),int(t['draw'])):t for t in read(d/'ledgers'/f'{f}_{s}.csv')}
        agg=defaultdict(lambda:defaultdict(lambda:np.zeros(7,int)))
        for t in read(r/'paths'/f'{s}.csv'):
            m=int(t['m']);id=t['id'];a=old.pop((id,m,int(t['draw'])))
            allq,q,F=[int(int(a[x])<=50) for x in ['Q120','Q','F']]
            alt=bool(int(a['case'])); flag=warn[id,m]
            hits=[F]+[int(int(t[k])<=50) for k in keys[1:]]
            numeric[m,alt,'Q120'][idx]+=allq;numeric[m,alt,'Q'][idx]+=q
            for k,val in zip(keys,hits):
                sw=q if flag else val
                numeric[m,alt,k][idx]+=val;numeric[m,alt,'switch_'+k][idx]+=sw
                if alt:numeric[m,2,k][idx]+=(q-sw)*int(a['y'])
            if alt:agg[m,a['edge'],a['case']][id]+=np.array([allq,q,*hits])
        assert not old and len(agg)==edges*5*3
        for (m,e,c),g in agg.items():
            assert len(g)==3
            q9=sum(a[1] for a in g.values())
            for full,q,F,j21,j63,k21,k63 in g.values():
                for key,hit in zip(['original',*keys[1:],'first_all','both_all'],[F,j21,j63,k21,k63,max(F,j21,j63),max(F,j21,j63,k21,k63)]):
                    numeric[m,3,key][idx]+=max(q9,3*hit)-3*full
    def test(x,denom,tails=(.025,.975)):
        zz=z@x.astype(float)
        return np.r_[x.sum(),[qs(zz,t) for t in tails]]*(100/(96*denom))
    den=45*edges
    signs=defaultdict(list)
    for m in (20,30,40):
        B=numeric[m,True,'Q120'];Q=numeric[m,True,'Q']
        for k in ['original',*keys[1:],'first_all','both_all']:
            check(bounds[f,m,k],'mean point_lo point_hi upper6 upper12 upper36',test(numeric[m,3,k],3*den,(.025,.975,1-.05/6,1-.05/12,1-.05/36)))
        for k in ['Q','Q120',*keys,*['switch_'+k for k in keys]]:
            X=numeric[m,True,k]
            Y=numeric[m,False,k]
            old=numeric[m,True,'switch_F' if k.startswith('switch') else 'F']
            check(act[f,m,k],'rate null null_lo null_hi delta_Q120 lo hi lower48 delta_original orig_lo orig_hi',np.r_[100*X.mean()/den,test(Y,10*edges),test(X-B,den,(.025,.975,.05/48)),test(X-old,den)])
        for k in keys:
            sw=numeric[m,True,'switch_'+k];C=Q-sw;L=B-Q;I=numeric[m,2,k]
            signs[k].append(L-C)
            for a,x in zip(['L','C','invariant','other','D'],[L,C,I,C-I,L-C]):
                check(loss[f,m,k],f'{a} {a}_lo {a}_hi',test(x,den))
    for k,(u,v,w) in signs.items():
        check(steps[f,k],'strict ordered tie20 tie40',[( (u<0)&(w>0)).sum(),((u<v)&(v<w)).sum(),sum(u==0),sum(w==0)])
print('verified',checked,'numeric entries; max absolute printed difference',mismatch)
(o/'verified.json').write_text(json.dumps(dict(entries=checked,maximum_error=float(mismatch)),indent=2))
