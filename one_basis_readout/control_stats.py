"""Paired secondary checks using rerun broad records. The original endpoints stay frozen."""
from pathlib import Path
import os,csv
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
out=R/'results'
def controls():
    stats=[];bounds=[];rates=[];bench=[]
    for j,(fam,base) in enumerate([('chain',281700),('ladder',281900)],1):
        seeds=range(base,base+96)
        def fetch(kind):
            return pd.concat([pd.read_csv(R/kind/f'{seed}.csv') for seed in seeds],ignore_index=True)
        c=fetch('controls');t=fetch('paths')
        assert (c.old==c.replay).all()
        assert c.groupby('id').random.nunique().max()==1
        cut=c[c.m>0]
        allq=c[c.m==0][['id','draw','old','wide','rand21','rand63']].rename(columns={'old':'ref','wide':'full','rand21':'fixed21','rand63':'fixed63'})
        x=t.merge(cut,on=['id','draw','m'],validate='one_to_one').merge(allq,on=['id','draw'],validate='many_to_one')
        assert len(x)==len(cut)==len(t)
        assert x.Q120.eq(x.ref).all() and x.Q.eq(x.old).all()
        routes=['first_J21','first_J63','energy_J21','energy_J63']
        names=['Q','Q120','F','wide','full','rand21','rand63','fixed21','fixed63']+routes
        x[names]=(x[names]<=50).astype(int)
        w=np.random.default_rng([181227,j]).multinomial(96,[1/96]*96,size=100000).astype(float)/96
        def ci(v):
            assert len(v)==96
            z=w@v
            return [v.mean(),*np.quantile(z,[.025,.975,.05/12,1-.05/12,.05/24,1-.05/24])]
        for m in (20,30,40):
            s=x[x.m.eq(m)]
            a=s[s.case>0];n=s[s.case==0]
            alt=a.groupby('seed')[names].mean()*100
            null=n.groupby('seed')[names].mean()*100
            for key in names:rates.append([fam,m,key,alt[key].mean(),*ci(null[key])[:3]])
            def diff(k,l):stats.append([fam,m,k,l,*ci((alt[k]-alt[l]).values)])
            diff('full','Q120')
            for terms in ('21','63'):
                diff('fixed'+terms,'Q120')
                diff('fixed'+terms,'full')
                diff('rand'+terms,'fixed'+terms)
                for ab in ['first_J','energy_J']:
                    assert np.max(abs((alt[ab+terms]-alt.Q120) - ((alt[ab+terms]-alt['rand'+terms])+(alt['rand'+terms]-alt['fixed'+terms])+(alt['fixed'+terms]-alt.Q120))))<1.e-9
            for key in routes:
                for other in ('rand'+key[-2:],'fixed'+key[-2:],'full'):
                    diff(key,other)
            for k in ('first_','energy_'):diff(k+'J63',k+'J21')
            # Each paired pilot has three continuations. Pool only the broad action across three pilots.
            z=a.groupby(['seed','edge','case','rep'])[names].mean()
            p=z.groupby(level=[0,1,2]).transform('mean')
            for broad in ['wide','Q']:
                for key in routes+['first_all','both_all']:
                    use=routes+['F'] if key=='both_all' else ['F']+routes[:2] if key=='first_all' else [key]
                    hi=np.maximum(p[broad],z[use].max(1))
                    gap=(hi-z.full).groupby(level=0).mean()*100
                    bounds.append([fam,m,broad,key,*ci(gap.to_numpy())])
            # Keep all three outcomes together in per-circuit companion results.
            for seed,row in alt.iterrows():
                bench.append([fam,seed,m]+row.tolist())
    def save(k,data,header):
        df=pd.DataFrame(data,columns=header.split())
        df.to_csv(out/(k+'.csv'),index=False,float_format='%.13g')
    cols=' pp lo hi lower12 upper12 lower24 upper24'
    save('comparison',stats,'family m rule reference'+cols)
    save('wide_bounds',bounds,'family m broad set'+cols)
    save('comparator_rates',rates,'family m rule detection null null_lo null_hi')
    save('comparator_by_circuit',bench,'family seed m '+' '.join(names))
    print(len(c)+len(pd.concat([pd.read_csv(R/'controls'/f'{seed}.csv') for seed in range(281700,281796)])),'baseline broad ranks reproduced')
if __name__=='__main__':controls()
