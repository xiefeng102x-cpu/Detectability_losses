"""Exploratory sensitivity to achieved size. Original decision thresholds remain unchanged."""
from analysis import *
a=read(R/'choices.csv')
b=pd.concat([read(p) for p in sorted((R/'ledgers').glob('*.csv'))])
d=a.merge(b,on='id',validate='1:1').sort_values(['seed','case','edge','rep'])
e=read(O/'extra_null_trials.csv')
d['policy']=np.where(d.warn_blind==1,d.Q80,d.F)
rows=[]
for fam,x in d.groupby('family'):
    neu=x[x.case==0];alt=x[x.case!=0];c=Clusters(alt)
    z=e[e.family==fam]
    for alpha in [25,50,100,'empirical']:
        vals={};ranks={};counts={}
        for k in ['F','Q80','policy','Q120','soft']:
            cutoff=alpha if isinstance(alpha,int) else int(np.sort(z[k].to_numpy())[len(z)//20])-1
            vals[k]=alt[k].le(cutoff).astype(int)
            ranks[k]=cutoff; counts[k]=int((neu[k]<=cutoff).sum())
        h=alt.warn_blind==1
        v=vals['Q80']-vals['F']
        for k in vals:
            rows.append([fam,alpha,k,ranks[k],counts[k],len(neu),vals[k].sum(),len(alt),*summary(c.rate(vals[k]-vals['F']))[:3]])
        if alpha!='empirical':
            rows.append([fam,alpha,'interaction','','','','','',*summary(c.rate(v,h)-c.rate(v,~h))[:3]])
s=pd.DataFrame(rows,columns='family setting method rank null_hits n_null hits n diff lo hi'.split())
s.to_csv(O/'size_check.csv',index=False);print(s[(s.setting=='empirical')|(s.method=='interaction')].round(5).to_string(index=False))
