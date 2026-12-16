"""Exploratory threshold sweep with no retuning of the locked decisions."""
from analysis import *
a=load();lock=json.loads((R/'locked.json').read_text())
rows=[];grid=[];plot={}
for fam,g in a.groupby('family'):
    b=g[g.case!=0].copy()
    c=Clusters(b)
    n=g[g.case==0]
    u=np.maximum(b.F,b.Q80)
    for var in ['blind','pilot','joint','weak']:
        d=b.sort_values(var,ascending=False)
        net=(d.Q80-d.F).cumsum().to_numpy()
        valid=np.r_[np.diff(d[var].to_numpy())!=0,True]
        totals=np.r_[d.F.sum(),d.F.sum()+net[valid]]
        rows.append([fam,var,len(totals),totals.max(),len(d),int(d.Q120.sum()),int(u.sum()),*summary(c.rate(u-b.Q120))[:3]])
    for t in np.r_[np.arange(-22,10.01,.05),lock['cut']['blind']]:
        wh=b.blind.ge(t);nwh=n.blind.ge(t)
        pred=np.where(wh,b.Q80,b.F)
        alarm=np.where(nwh,n.Q80,n.F)
        grid.append([fam,t,int(wh.sum()),int(b.y[wh].sum()),int(b.y[~wh].sum()),int(pred.sum()),int(alarm.sum())])
    plot[fam]=dict(n=len(b),z=int(b.y.sum()),m=len(n),F=int(b.F.sum()),Q=int(b.Q80.sum()),all=int(b.Q120.sum()),soft=int(b.soft.sum()),points=[list(row[1:]) for row in grid if row[0]==fam])
x=pd.DataFrame(rows,columns='family score cutpoints hindsight_best n Q120 union_F_Q80 union_minus_Q120 lo hi'.split())
x.to_csv(O/'frontier.csv',index=False);print(x.to_string(index=False))
pd.DataFrame(grid,columns='family cutoff n_warn warn_inv low_inv n_detect n_false'.split()).to_csv(O/'thresholds.csv',index=False)
(R/'figures'/'interactive.html').write_text((R/'interface_template.html').read_text(encoding='utf8').replace('DATA_INPUT',json.dumps(plot,separators=(',',':'))),encoding='utf8')
