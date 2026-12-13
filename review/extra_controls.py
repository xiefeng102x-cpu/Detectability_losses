"""Post-review sensitivity analysis, not additional primary endpoints."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
from sklearn.linear_model import LogisticRegression
R=Path(__file__).resolve().parents[1]
O=R/'review'
a=pd.read_csv(R/'results_p0/p0_trials_dev_test.csv',float_precision='round_trip')
dev=a[(a.cohort=='dev')&(a.case!='clean')]
test=pd.concat([a[a.cohort=='test'],pd.read_csv(O/'transfer_p0.csv',float_precision='round_trip')]).copy()
for suffix,removed in [('',[]),('9',['pred_gain','share'])]:
    cols=[c for c in dev.columns[16:] if c not in removed]
    x=dev[cols].to_numpy()
    mu,sd=x.mean(0),x.std(0)+1e-8
    def pred(m):
        m=LogisticRegression(C=.5,max_iter=1000).fit((x-mu)/sd,(dev[m]<=.05).astype(int))
        return m.predict_proba((test[cols].to_numpy()-mu)/sd)[:,1]
    f=pred('focus');q=pred('fresh_quad')
    test['adapt'+suffix]=np.where(f>=q,test.focus,test.fresh_quad)
    if not suffix:
        test['f']=f
        test['q']=q
        test['choose']=np.where(f>=q,'focus','quadratic')
for key in ['focus','fresh_quad','full_quad','soft_quad','adapt','adapt9','comb_soft']:
    test[key]=(test[key]<=.05).astype(int)
rows=[];acts=[];comp=[]
def ci(g,u,v):
    d=(g[u]-g[v]).groupby(g.seed).mean()
    assert len(d)==20
    h=t.ppf(.975,19)*d.sem()
    return [d.mean(),d.mean()-h,d.mean()+h]
for cohort,g in test.groupby('cohort'):
    alt=g[g.case!='clean']
    for cat,df in [('all',alt),('CX',alt[alt.case.isin(['weak','middle','strong'])]),*list(g.groupby('case'))]:
        rows.append([cohort,cat,len(df),*df[['full_quad','fresh_quad','adapt','focus','soft_quad','adapt9','comb_soft']].sum(),df.adapt.sum()-df.fresh_quad.sum(),*ci(df,'adapt','fresh_quad'),*ci(df,'adapt','full_quad')])
    for k,z in alt.groupby('choose'):
        acts.append([cohort,k,len(z),*z[['f','q','focus','fresh_quad']].mean(),(z.f-z.q).mean(),(z.focus-z.fresh_quad).mean()])
    for u,v in [('adapt','adapt9'),('adapt','soft_quad'),('adapt','full_quad'),('adapt','fresh_quad'),('fresh_quad','full_quad')]:
        comp.append([cohort,u,v,*ci(alt,u,v)])
for fn,data,cols in [('policy_by_shift',rows,'cohort shift n fullQ freshQ adapt focus softQ adapt9 comb_soft net diff low high vs_full vs_full_lo vs_full_hi'),('policy_by_choice',acts,'cohort choice n pf pq f q delta_pred delta_obs'),('policy_comparison',comp,'cohort u v delta low high')]:
    d=pd.DataFrame(data,columns=cols.split())
    d.to_csv(O/(fn+'.csv'),index=False)
    print(d.round(5).to_string(index=False))
for name in ['test','stress']:
    d=pd.read_csv(R/f'tables/budget_{name}_alt.csv')
    print(name,d.groupby('case')[['pr_select','adaptive']].agg(['mean','size']).round(4))
# Invert Fisher survival p = z(1-log z), z=p_pilot*p_confirm for each branch.
data=pd.concat([a,pd.read_csv(O/'null_extension.csv',float_precision='round_trip'),pd.read_csv(O/'transfer_p0.csv',float_precision='round_trip')],ignore_index=True)
for m,n in [('focus','focus'),('top5','top5_quad'),('soft','soft_quad')]:
    p=data['comb_'+m].to_numpy()
    lo=np.zeros(len(p))
    hi=np.ones(len(p))
    for i in range(64):
        z=(lo+hi)/2
        ok=z*(1-np.log(z))<p
        lo=np.where(ok,z,lo);hi=np.where(ok,hi,z)
    data['inferred_'+m]=hi/data[n].to_numpy()
p=data[['inferred_focus','inferred_top5','inferred_soft']].to_numpy()
assert np.max(np.ptp(p,axis=1))<1e-10 and np.max(np.abs(np.round(p,3)-p))<1e-10
out=data[['cohort','seed','case','edge','rep','inferred_focus']].copy()
out['prefix']=np.where((data.index>=len(a))&(data.index<len(a)+3600),80522,80521)
out['inferred_focus']=out.inferred_focus.round(3)
out.to_csv(O/'recovered_pilot_p.csv',index=False)
print('Fisher',len(p),np.max(np.ptp(p,axis=1)))
