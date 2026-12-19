"""Exploratory one-sided upper limits for pilot minus Dual. Equal change weights."""
from pathlib import Path
import os, numpy as np,pandas as pd
os.chdir(Path(__file__).resolve().parent)
rows=[]
for j,(family,start) in enumerate([('CX',281700),('CZ',281900)],1):
    w=np.random.default_rng([181227,j]).multinomial(96,[1/96]*96,size=100000)/96
    obs=[]
    for s in range(start,start+96):
        t=str(s)+'.csv'
        a=pd.read_csv('records/paths/'+t)
        g=a[a.case>0].merge(pd.read_csv('records/schedules/'+t),on=['id','draw'],validate='many_to_one')
        z=(g[['first_J63','energy_J63','dual']]<=50).groupby(g.m).mean()
        obs.append((z.iloc[:,:2].to_numpy()-z[['dual']].to_numpy())*100)
    A=np.array(obs).reshape(96,6)
    for h,q in enumerate((w@A).T):
        rows.append([family,20+h//2*10,['J63','E63'][h%2],A[:,h].mean(),*np.quantile(q,[.025,.975,1-.05/12,1-.05/48,.05/48])])
df=pd.DataFrame(rows,columns='family m rule delta lo hi upper12 upper48 lower48'.split())
df.to_csv('results/upper.csv',index=False)
print(df.round(3).to_string(index=False))
