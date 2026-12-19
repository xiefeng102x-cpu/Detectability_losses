"""Exploratory one-term quadratic control and physically invariant strata.
The rate in a stratum is a ratio of totals; the contribution uses the overall denominator."""
from simulate import *
import pandas as pd
A=r/'article'
def stats():
    allrows=[];strata=[];ledger=[]
    H=pd.read_csv(A/'support.csv',dtype={'mask':str}).set_index(['seed','edge','case','basis'])
    for j,(fam,start) in enumerate([('chain',281700),('ladder',281900)],1):
        boot=np.random.default_rng([181227,j]).multinomial(96,[1/96]*96,100000).astype(float)
        def fetch(folder):
            return pd.concat([pd.read_csv(r/folder/f'{s}.csv') for s in range(start,start+96)],ignore_index=True)
        orig=fetch('paths')
        frame=orig.merge(fetch('matched'),on=['id','m','draw'],validate='one_to_one')
        assert len(orig)==len(frame)==(79200 if fam=='chain' else 110880)
        acts=['F','J1','first_J21','first_J63']
        frame[acts]=frame[acts].le(50).astype(int)
        for m in (20,30,40):
            z=frame[frame.m==m].copy()
            alt=z[z.case!=0].copy();null=z[z.case==0]
            ix=pd.MultiIndex.from_frame(alt[['seed','edge','case','first']])
            alt['r']=H.reindex(ix)['rank'].to_numpy()
            assert np.array_equal((alt.r==0).astype(int),alt.basis_blind)
            assert np.all(alt.basis_blind<=alt.y)
            alt['change']=alt.first_J63-alt.J1
            den=alt.groupby('seed').size().to_numpy()
            assert len(den)==96 and np.all(den==den[0])
            def row(x,key):
                assert len(x)==96
                vals=boot@x/96
                return [fam,m,key,x.mean(),*np.quantile(vals,[.025,.975,.05/12])]
            means=alt.groupby('seed')[acts].mean()*100
            n=null.groupby('seed')[acts].mean()*100
            for key in acts:
                allrows+=[row(means[key].to_numpy(),key),row(n[key].to_numpy(),key+'_null')]
            for l,u,name in [('F','J1','test'),('J1','first_J21','low'),('first_J21','first_J63','higher'),('J1','first_J63','total'),('F','first_J63','original')]:
                allrows.append(row((means[u]-means[l]).to_numpy(),name))
            for g,mask in [('basis',alt.r.eq(0)),('parity_only',alt.y.eq(1)&alt.r.gt(0)),('sensitive',alt.y.eq(0)),('all_invariant',alt.y.eq(1))]:
                y=alt.loc[mask]
                bn=y.groupby('seed').size().reindex(means.index,fill_value=0).to_numpy()
                assert y.groupby('id').size().eq(3).all()
                out=[fam,m,g,len(y)//3,len(alt)//3,len(y)*100/len(alt)]
                for key in ['J1','first_J21','first_J63','change']:
                    b=y.groupby('seed')[key].sum().reindex(means.index,fill_value=0).to_numpy()
                    fnum=boot@b; fden=boot@bn
                    assert min(fden)>0
                    out.extend([100*b.sum()/bn.sum(),*np.quantile(100*fnum/fden,[.025,.975])])
                out.append(y.change.sum()*100/len(alt))
                strata.append(out)
                for seed in means.index:
                    sub=y[y.seed==seed]
                    ledger.append([fam,m,seed,g,len(sub),*sub[acts].sum().tolist()])
    def save(name,rows,cols):
        pd.DataFrame(rows,columns=cols.split()).to_csv(A/(name+'.csv'),index=False,float_format='%.13g')
    save('paired',allrows,'family m metric value lo hi lower12')
    save('strata',strata,'family m stratum pilots total share J1 J1lo J1hi J21 J21lo J21hi J63 J63lo J63hi gain lo hi contribution')
    save('counts',ledger,'family m seed stratum trials F J1 J21 J63')
    a=pd.read_csv(A/'paired.csv')
    print(a.pivot(index=['family','m'],columns='metric',values='value').round(3).to_string())
    print(pd.read_csv(A/'strata.csv').query('stratum!="all_invariant"')[['family','m','stratum','pilots','share','J1','J21','J63','gain','contribution']].round(2).to_string(index=False))
if __name__=='__main__':stats()
