"""All units in percentage points or percent. One row per reference circuit is resampled."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parent
out=r/'results'
out.mkdir(exist_ok=True)
routes=['first_J21','first_J63','energy_J21','energy_J63']
def summarise():
    counts=[];results=[];summ=[];derived=[];rev=[];cells=[];sets=[]
    baseline=pd.read_csv(r/'base/decision/results/directed.csv')
    for idx,(family,first) in enumerate([('chain',281700),('ladder',281900)],1):
        raw=pd.concat([pd.read_csv(r/'paths'/f'{s}.csv') for s in range(first,first+96)],ignore_index=True)
        assert raw.first_parity.eq(raw.F).all() and raw.energy_parity.eq(raw.F).all()
        assert not raw.duplicated(['id','m','draw']).any()
        assert raw.groupby(['id','m']).size().isin([1,3]).all()
        assert raw.groupby(['id','draw']).Q120.nunique().max()==1
        actions=['Q','Q120','F']+routes
        assert all(raw[a].between(1,1000).all() for a in actions)
        raw[actions]=(raw[actions]<=50).astype(int)
        for k in ['F']+routes:raw['switch_'+k]=np.where(raw.warn,raw.Q,raw[k])
        weights=np.random.default_rng([181227,idx]).multinomial(96,[1/96]*96,100000)/96
        def ci(x):
            a=x.to_numpy() if isinstance(x,pd.Series) else np.asarray(x)
            assert a.shape==(96,) and np.isfinite(a).all()
            z=weights@a
            return [a.mean(),*np.quantile(z,[.025,.975,1-.05/6,1-.05/12,1-.05/36,.05/48])]
        for m in (20,30,40):
            z=raw[raw.m==m].copy()
            alt=z[z.case>0].copy();ns=z[z.case==0]
            n=225 if idx==1 else 315
            assert (alt.groupby('seed').size()==n).all()
            by=['seed','edge','case','rep','id','warn','y','first','energy']
            p=alt.groupby(by,as_index=False)[actions].mean()
            assert len(p)==96*n//3 and len(ns)==(4800 if idx==1 else 6720)
            q=p.groupby(['seed','edge','case']).Q.transform('mean')
            oracle={'original':np.maximum(q,p.F)}
            for route in routes:oracle[route]=np.maximum(q,p[route])
            oracle['first_all']=np.maximum.reduce([q,p.F,p.first_J21,p.first_J63])
            oracle['both_all']=np.maximum.reduce([q]+[p[k] for k in ['F']+routes])
            pc=p.groupby('seed').Q120.mean()
            for k,x in oracle.items():
                diff=(pd.Series(x,index=p.index).groupby(p.seed).mean()-pc)*100
                est=ci(diff)
                if k=='original':
                    ref=baseline.query('family==@family and m==@m and group=="bound"').iloc[0]
                    assert abs(ref.estimate-est[0])<1e-8 and abs(ref.limit-est[3])<1e-8
                results.append([family,m,k,*est])
                for seed,v in diff.items():cells.append([family,m,seed,'U_'+k,v])
            def per(df,k):return df.groupby('seed')[k].mean()*100
            for k in ['Q120','Q','F','switch_F']+routes+['switch_'+a for a in routes]:
                rate=per(alt,k);size=per(ns,k)
                delta=rate-per(alt,'Q120')
                old='switch_F' if k.startswith('switch') else 'F'
                imp=rate-per(alt,old)
                e=ci(delta);g=ci(imp)
                summ.append([family,m,k,rate.mean(),*ci(size)[:3],*e[:3],e[-1],*g[:3]])
                for seed,v in delta.items():cells.append([family,m,seed,'power_'+k,v])
            for k in ['F']+routes:
                L=alt.Q120-alt.Q;C=alt.Q-alt['switch_'+k]
                I=C*alt.y
                d=(L-C).groupby(alt.seed).sum()
                val=lambda x:ci(x.groupby(alt.seed).mean()*100)[:3]
                derived.append([family,m,k,*val(L),*val(C),*val(I),*val(C-I),*val(L-C)])
                for seed,val0 in d.items():rev.append([family,seed,m,k,val0,n])
            sets.append([family,m,len(p),len(ns),100*(p['first']!=p.energy).mean(),100*p.warn.mean(),2*(15*m+120-m)])
    def put(name,rows,cols):
        frame=pd.DataFrame(rows,columns=cols.split())
        frame.to_csv(out/(name+'.csv'),index=False,float_format='%.13g')
        return frame
    b=put('bounds',results,'family m set mean point_lo point_hi upper6 upper12 upper36 lower48')
    a=put('actions',summ,'family m rule rate null null_lo null_hi delta_Q120 lo hi lower48 delta_original orig_lo orig_hi')
    put('loss',derived,'family m action '+' '.join(k+t for k in ['L','C','invariant','other','D'] for t in ('','_lo','_hi')))
    h=put('integer',rev,'family seed m action D_numerator denominator')
    for (family,k),g in h.groupby(['family','action']):
        w=g.pivot(index='seed',columns='m',values='D_numerator')
        x,y,z=w[20],w[30],w[40]
        counts.append([family,k,int(((x<0)&(z>0)).sum()),int(((x<y)&(y<z)).sum()),int((x==0).sum()),int((z==0).sum())])
    put('reversals',counts,'family action strict ordered tie20 tie40')
    put('per_circuit',cells,'family m seed metric pp')
    put('settings',sets,'family m changed null different_basis_pct warning_pct focused_settings')
    print(b[['family','m','set','mean','upper6','upper12','upper36']].round(3).to_string(index=False))
    print(a[['family','m','rule','rate','null','delta_Q120','lower48']].round(2).to_string(index=False))
if __name__=='__main__':summarise()
