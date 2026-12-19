"""Reweight the five distinct physical sites of CZ perturbation #5 within that case only."""
import os,numpy as np,pandas as pd
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
s=Path('records')
records=[]
paths=[]
for i in range(281900,281996):
    t=f'{i}.csv'
    f=pd.read_csv(s/'paths'/t)
    y=pd.read_csv(s/'controls'/t)
    a=f[f.case>0].merge(y[y.m==0][['id','draw','rand63','wide']],on=['id','draw'],validate='many_to_one')
    paths.append(a.merge(pd.read_csv(s/'schedules'/t)[['id','draw','dual']],on=['id','draw'],validate='many_to_one'))
d=pd.concat(paths)
d['site']=np.array([3,4,5,1,5,2,4])[d.edge]
d['weight']=np.where(d.case==5,7/5/np.where(d.site.isin([4,5]),2.,1.),1.)
assert np.allclose(d.groupby(['seed','m','case']).weight.sum(),63.)
for m,z in d.groupby('m'):
    for main in ['first_J63','energy_J63']:
        for control in ['wide','rand63','dual']:
            effect=100*(z[main].le(50).astype(int)-z[control].le(50).astype(int))
            equal=(effect*z.weight).mean()
            records.append({'m':m,'action':main,'comparator':control,'original':effect.mean(),'equal_sites':equal,'difference':equal-effect.mean()})
x=pd.DataFrame(records)
x.to_csv('results/sites.csv',index=False)
print(x.round(4).to_string(index=False))
