"""Independent reconstruction from rank ledgers. No manuscript analysis imports."""
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
os.chdir(Path(__file__).resolve().parent)
base=Path('records');output=Path('results')
new=True
masks=pd.read_csv(base/'support.csv',dtype={'mask':str})
assert (masks['sensitive']==64-2**(6-masks['rank'])).all()
assert masks['mask'].str.count('0').eq(masks.sensitive).all()
raw=[];tests=[];mix=[];sensitivity=[];diag=[];geometry=[];shift=[];checks=[];curves=[];stratci=[];menus=[];restr=[]
def get(fam,seed):
    def load(sub):return pd.read_csv((Path('records/schedules') if sub=='new' else base/sub)/f'{seed}.csv')
    a=load('paths');b=load('matched');c=load('controls')
    keys=['id','draw','m']
    def joint(df,addition,k=keys):return df.merge(addition,on=k,validate='one_to_one' if len(k)==3 else 'many_to_one')
    z=joint(a,b)
    assert (c.old==c.replay).all()
    all0=c[c.m==0][['id','draw','random','wide','rand63','old']].rename(columns={'rand63':'R0','wide':'Q763','old':'Q153'})
    z=joint(z,c[c.m!=0][['id','draw','m','rand63','old','wide']].rename(columns={'rand63':'Rm'}))
    z=joint(z,all0,keys[:2])
    assert len(z)==len(a) and z.old.eq(z.Q).all() and (z.Q153==z.Q120).all()
    assert (z.first_parity==z.F).all() and (z.energy_parity==z.F).all()
    if new:
        z=joint(z,load('new'),keys[:2]);assert (z.R0==z.R0check).all() and len(z)==len(a)
    return z.rename(columns={'first_J21':'J21','first_J63':'J63','energy_J63':'E63','energy_J21':'E21'})
def out(f,name):
    pd.DataFrame(f).to_csv(output/(name+'.csv'),index=False,float_format='%.10f')
extra=['Z','X2','dual','hist'] if new else []
terms='F J1 J21 J63 E21 E63 Q Q153 Q763 R0 Rm wide'.split()+extra
def operating(null,alt):
    h=np.bincount(null,minlength=1001)
    target=len(null)*.05;u=np.cumsum(h)
    cut=np.argmax(u>=target)
    frac=(target-u[cut-1])/h[cut]
    return ((alt<cut)+(alt==cut)*frac).mean()*100
for slot,(family,start) in enumerate([('CX',281700),('CZ',281900)],1):
    d=pd.concat([get(family,s) for s in range(start,start+96)],ignore_index=True)
    assert d[terms].min().min()>=1 and d[terms].max().max()<=1000
    assert d['seed'].nunique()==96 and d.groupby(['id','m']).size().isin([1,3]).all()
    print(family,len(d),'joined',flush=True)
    pool=masks[masks.seed.between(start,start+95)]
    h=pool.set_index(['seed','edge','case','basis'])['rank']
    blind=(pool['rank']==0).mean()
    print('blind',blind,'max random',1-.95*blind)
    w=np.random.default_rng([181227,slot]).multinomial(96,np.repeat(1/96,96),100000).astype(float)/96
    def ci(a):
        z=np.array(a,float);assert z.shape==(96,)
        return [z.mean(),*np.quantile(w@z,[.025,.975,.05/48,.05/24,1-.05/6,1-.05/12])]
    for m in [20,30,40]:
        f=d[d.m==m].copy();nul=f[f.case==0];alt=f[f.case!=0].copy()
        n=len(alt)
        for v in ['first','energy','random']:
            alt['r_'+v]=h.reindex(pd.MultiIndex.from_frame(alt[['seed','edge','case',v]])).values
        assert (alt.basis_blind==alt.r_first.eq(0)).all()
        sensitivity.append(dict(family=family,m=m,first_z_pct=100*alt['first'].eq(0).mean(),different_pct=100*alt['first'].ne(alt.energy).mean()))
        A=alt[terms].le(50).astype(int);N=nul[terms].le(50).astype(int)
        group=A.groupby(alt.seed)
        avg=group.mean()*100
        assert group.size().nunique()==1
        sample=A.groupby([alt[k] for k in ['seed','edge','case','rep']]).mean()
        Qpool=sample.groupby(level=[0,1,2]).transform('mean')
        for k in terms:
            raw.append(dict(family=family,m=m,action=k,n_alt=n,n_null=len(nul),power=A[k].mean()*100,fpr=N[k].mean()*100,matched5=operating(nul[k].values,alt[k].values)))
        def compare(a,b):
            x=avg[a]-avg[b];t=ci(x)
            tests.append(dict(family=family,m=m,contrast=a+'-'+b,delta=t[0],lo=t[1],hi=t[2],lower48=t[3],lower24=t[4],wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum())))
        for a,b in [('J1','F'),('J21','J1'),('J63','J21'),('E63','J63'),('J63','J1'),('Rm','R0'),('J63','Rm')]+[(a,b) for a in ['J63','E63'] for b in ['R0','Q153','Q763']+extra]:
            compare(a,b)
        for focus in ['F','J63']:
            best=sample[focus].combine(Qpool.Q,max)
            nofuture=sample[focus]-sample.Q153
            upper=ci((best-sample.Q153).groupby(level=0).mean()*100)
            checks.append(dict(family=family,m=m,focus=focus,gain=nofuture.mean()*100,foresight=upper[0],up=upper[5 if focus=='F' else 6]))
        for label,opts,ref,act,K in [
            ('F',['F'],'Q153','Q',6),('J21',['J21'],'Q153','Q',12),('J63',['J63'],'Q153','Q',12),
            ('first',['F','J21','J63'],'Q153','Q',36),
            ('both',['F','J21','J63','E21','E63'],'Q153','Q',36),
            ('wide',['J63'],'Q763','wide',12)]:
            z=np.maximum(Qpool[act],sample[opts].max(axis=1))-sample[ref]
            z=z.groupby(level=0).mean().to_numpy()*100
            menus.append([family,m,label,z.mean(),np.quantile(w@z,1-.05/K)])
        for a,b in [('E63','dual'),('J63','Q763')]:
            vals=(A[a]-A[b]).groupby([alt.seed,alt.case]).mean().unstack()*100
            x=vals[1].values;y=vals.loc[:,2:].mean(axis=1).values
            xs=w@x;ys=w@y
            for target in (0.,1.):
                ok=(xs>target)&(ys<target)
                crossing=x.mean()>target and y.mean()<target
                pt=(target-y.mean())/(x.mean()-y.mean()) if crossing else np.nan
                lo,hi=np.quantile((target-ys[ok])/(xs[ok]-ys[ok]),[.025,.975]) if crossing else (np.nan,np.nan)
                restr.append([family,m,a,b,x.mean(),y.mean(),target,pt,lo,hi,ok.mean()])
            if m==20 and a=='E63':
                for q in np.linspace(0,1,101):
                    curves.append([family,q,q*x.mean()+(1-q)*y.mean(),*np.quantile(q*xs+(1-q)*ys,[.025,.975])])
        for rule,key in [('J63','first'),('E63','energy'),('R0','random'),('Rm','random')]:
            invariant=alt['r_'+key].eq(0)
            b=invariant.mean();y=A[rule]
            geometry.append(dict(family=family,m=m,rule=rule,blind_pct=100*b,blind_fpr=y[invariant].mean()*100,active_power=y[~invariant].mean()*100,cap=100*(1-.95*b),uniform_cap=100*(1-.95*blind),power=100*y.mean()))
        for case in range(1,6):
            for typ,mask in [('only',alt.case==case),('omit',alt.case!=case)]:
                grouped=A[mask].groupby(alt.loc[mask,'seed']).mean()*100
                row=dict(family=family,m=m,case=case,group=typ)
                for a,b in [('J63','R0'),('E63','R0'),('J63','J1'),('J63','J21'),('J63','Q763')]+([('J63','dual'),('E63','dual')] if new else []):
                    r=ci(grouped[a]-grouped[b]);s=a+'-'+b
                    row.update({s:r[0],s+'_lo':r[1],s+'_hi':r[2]})
                mix.append(row)
        for id_,mask in [('all blind',alt.basis_blind.eq(1)),('one blind',alt.y.eq(1)&alt.basis_blind.eq(0)),('neither',alt.y.eq(0))]:
            sub=A[mask]
            xy=(sub.J63-sub.J1).groupby(alt.loc[mask,'seed']).sum().reindex(avg.index,fill_value=0)
            z=sub.groupby(alt.loc[mask,'seed']).size().reindex(avg.index,fill_value=0)
            assert np.min(w@z.values)>0
            stratci.append([family,m,id_,100*xy.sum()/z.sum(),*np.quantile(100*(w@xy.values)/(w@z.values),[.025,.975])])
            diag.append(dict(family=family,m=m,group=id_,pilots=len(sub)//3,J1=sub.J1.mean()*100,J63=sub.J63.mean()*100,contribution=(sub.J63-sub.J1).sum()/n*100))
        for a in ['F','J21','J63']:
            num=(A.Q153-A.Q-(A.Q-A[a])*(1-alt.warn)).groupby(alt.seed).sum()
            shift.extend(dict(family=family,m=m,seed=j,rule=a,D=v) for j,v in num.items())
        print(family,m,'done',flush=True)
out(raw,'rates');out(tests,'contrasts');out(checks,'bounds');out(mix,'mixture');out(diag,'strata');out(geometry,'geometry');out(shift,'switch')
u=pd.DataFrame(shift).pivot(index=['family','seed','rule'],columns='m',values='D')
print('reversals',((u[20]<0)&(u[40]>0)).groupby(level='rule').sum().to_dict())

for name,rows,fields in [('menus',menus,'family m action value upper'),('conditional',stratci,'family m group delta lo hi'),('curves',curves,'family weight delta lo hi'),('thresholds',restr,'family m A B ch1 other target cut lo hi viable')]:
    pd.DataFrame(rows,columns=fields.split()).to_csv(output/(name+'.csv'),index=False)
out(sensitivity,'selections')
diagnosis=pd.read_csv(base/'diagnostic.csv')
assert len(diagnosis)==17200 and diagnosis.id.nunique()==172
print('Diagnostic rejections',diagnosis[['J1','J21','J63']].le(50).sum().to_dict())
