"""Reconstruct the learned branch, all table 4 contrasts and subset controls from raw records."""
from pathlib import Path
from hashlib import sha256
import pandas as pd,numpy as np
from scipy.stats import t,binomtest
from sklearn.linear_model import LogisticRegression
R=Path(__file__).resolve().parents[1]
O=R/'review'
a=pd.read_csv(R/'results_p0'/'p0_trials_dev_test.csv',float_precision='round_trip')
assert len(a)==3888 and not a.duplicated(['cohort','seed','edge','case','rep']).any()
dev=a[(a.cohort=='dev')&(a.case!='clean')]
assert len(dev)==1440
x=dev.loc[:,'peak':].to_numpy()
norm=lambda a: (a.loc[:,'peak':].to_numpy()-x.mean(0))/(x.std(0)+1e-8)
test=a[a.cohort=='test'].copy()
ext=pd.read_csv(O/'null_extension.csv',float_precision='round_trip')
def fit(m):
    return LogisticRegression(C=.5,max_iter=1000).fit(norm(dev),dev[m]<=.05)
f,q=fit('focus'),fit('fresh_quad')
for df in [test,ext]:
    pick=f.predict_proba(norm(df))[:,1]>=q.predict_proba(norm(df))[:,1]
    df['adapt_fq']=np.where(pick,df.focus,df.fresh_quad)
    for suffix in ['soft','top5','focus']:
        val=df['comb_'+suffix].to_numpy()
        # Combined p = z*(1-log z), z=p_pilot*p_conf. Pilot p was not archived.
        assert ((val>=0)&(val<=1)).all()
null=test[test.case=='clean']
alt=test[test.case!='clean']
print('hit',int(alt.oracle_hit.sum()),len(alt),alt.oracle_hit.mean())
summary=pd.read_csv(R/'results_p0/p0_summary.csv').set_index('method')
b=(alt[summary.index]<=.05).groupby(alt.seed).mean()
assert len(b)==20 and len(null)==360 and len(alt)==1800
rows=[]
for m in summary.index:
    delta=b[m]-b.full_quad
    half=t.ppf(.975,19)*delta.sem()
    observed=[(null[m]<=.05).mean(),b[m].mean(),delta.mean(),delta.mean()-half,delta.mean()+half,(delta>0).sum(),(delta<0).sum()]
    assert np.max(np.abs(observed-summary.loc[m].to_numpy()))<.000051,m
    row=[m,*observed]
    for data in (null,ext):
        count=int((data[m]<=.05).sum())
        ci=binomtest(count,len(data),.05).proportion_ci(method='wilson')
        row.extend([count,len(data),count/len(data),ci.low,ci.high,data[m].mean()])
    rows.append(row)
cols=['method',*summary.columns]+[p+k for p in ['orig_','new_'] for k in ['count','n','rate','wilson_low','wilson_high','mean_p']]
df=pd.DataFrame(rows,columns=cols)
df_null=df.copy()
df.to_csv(O/'p0_checked.csv',index=False)
print(df[['method','orig_count','orig_rate','new_count','new_rate','new_wilson_low','new_wilson_high']].round(5).to_string(index=False))
rows=[]
for u,v in [('adapt_fq','fresh_quad'),('adapt_fq','focus'),('soft_quad','fresh_quad'),('comb_soft','soft_quad'),('comb_focus','focus'),('oracle_split','focus'),('oracle_full','oracle_split')]:
    d=b[u]-b[v]
    h=t.ppf(.975,19)*d.sem()
    rows.append([u,v,d.mean(),d.mean()-h,d.mean()+h,(d>0).sum(),(d<0).sum()])
d=pd.DataFrame(rows,columns='u v diff low high wins losses'.split())
d.to_csv(O/'p0_extra.csv',index=False)
print(d.round(5).to_string(index=False))
g=pd.read_csv(O/'gate_trials.csv')
g=g[~g.case.isin(['clean','omit'])]
rows=[]
for c,a in g.groupby('cohort'):
    for j in ('all','no_phase','phase'):
        z=a if j=='all' else a[(a.case=='phase')==(j=='phase')]
        w=(z[['Q','HistQuad','adaptive']]<=.05).groupby(z.seed).mean()
        d=w.Q-w.HistQuad
        h=t.ppf(.975,19)*d.sem()
        rows.append([c,j,*w.mean(),d.mean(),d.mean()-h,d.mean()+h])
    print('phase threshold',c,-rows[-2][-3]/(rows[-1][-3]-rows[-2][-3]))
df=pd.DataFrame(rows,columns='cohort mix Q HistQuad adaptive Q_minus_H low high'.split())
print(df.round(5).to_string(index=False))
df.to_csv(O/'mix_sensitivity.csv',index=False)
if (R/'work/p0_replay/p0_summary.csv').exists():
    files=list((R/'results_p0').glob('*.csv'))
    for f in files:
        assert f.read_bytes()==(R/'work/p0_replay'/f.name).read_bytes(),f
    (O/'p0_replay.txt').write_text(''.join('MATCH '+sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files))

(R/'tables/nullplus.tex').write_text(''.join(r'\texttt{'+r.method.replace('_',r'\_')+'} & '+str(r.orig_count)+f' & {r.orig_rate:.3f} & {r.new_count} & {r.new_rate:.3f} '+r'\\'+'\n' for r in df_null.itertuples()))
a=pd.concat(pd.read_csv(f) for f in sorted((R/'study').glob('test_*.csv')))
a=a[~a.case.isin(['clean','omit'])].copy()
a['recommend']=a[['pr_focus','pr_broad']].max(axis=1)>=.80
b=a[a.recommend].sort_values('T').drop_duplicates(['seed','edge','case','rep'])
flags=b.assign(hit=b.adaptive<=.05).groupby('case').hit.agg(['sum','size'])
assert flags['sum'].sum()==745 and flags['size'].sum()==822
print(flags)
flags.to_csv(O/'triage.csv')
