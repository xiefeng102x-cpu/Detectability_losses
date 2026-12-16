"""Post hoc decomposition of detection gains. Oracle invariance is evaluated only after commitment."""
from analysis import *
d=load()
rows=[];joint=[];blind=[]
for name,g in d[d.case!=0].groupby('family'):
    c=Clusters(g)
    y=g.y==1
    h=g.warn_blind==1
    def keep(label,v):rows.append([name,label,*summary(v)])
    for u in ['Q80','B','soft']:
        v=g[u]-g.F
        ideal=np.where(y,g[u],g.F)
        keep('oracle_'+u,c.rate(ideal))
        keep('oracle_'+u+'_minus_Q120',c.rate(ideal-g.Q120))
        keep('oracle_'+u+'_minus_always',c.rate(ideal-g[u]))
        keep('oracle_'+u+'_minus_soft',c.rate(ideal-g.soft))
        keep('oracle_'+u+'_minus_blind_Q80',c.rate(ideal-g.blind_Q80))
        for z,where in [('inv',y),('other',~y)]:
            keep(u+'_minus_F_'+z+'_high',c.rate(v,h&where))
            keep(u+'_minus_F_'+z+'_low',c.rate(v,~h&where))
            keep(u+'_minus_F_'+z,c.rate(v,where))
            keep(u+'_gains_veto_'+z,c.rate(v*h*where))
    for z,where in [('inv',y),('other',~y)]:
        for level,risk in [('high',h),('low',~h)]:
            f=g[where&risk]
            joint.append([name,z,level,len(f),f.F.sum(),f.Q80.sum(),f.B.sum(),f.soft.sum(),f.Q120.sum(),(f.Q80-f.F).sum(),int((f.Q80>f.F).sum()),int((f.Q80<f.F).sum())])
    for u in ['F','Q80','Q120','soft','ratio_Q80','pilot_Q80','joint_Q80']:
        keep('blind_Q80_minus_'+u,c.rate(g.blind_Q80-g[u]))
    for u in ['Q80','B']:
        delta=g[u]-g.F
        zhigh=c.rate(y,h);zlow=c.rate(y,~h)
        dh1=c.rate(delta,h&y);dl1=c.rate(delta,~h&y)
        dh0=c.rate(delta,h&~y);dl0=c.rate(delta,~h&~y)
        mix=(zhigh-zlow)*((dh1+dl1)-(dh0+dl0))*.5
        within=((zhigh+zlow)*(dh1-dl1)+(2-zhigh-zlow)*(dh0-dl0))*.5
        assert np.allclose(mix+within,c.rate(delta,h)-c.rate(delta,~h))
        keep('composition_'+u,mix);keep('within_'+u,within)
    for key in ['blind','weak','pilot','joint']:
        q=matched(c,g[key],g.warn_blind)[0]['matched_auc']
        blind.append([name,key,*summary(q)])
        if key=='blind':s=q
        else:keep('matched_AUC_blind_minus_'+key,s-q)
    print(name,'# choices (invariant, F)',y.sum(),g.F[y].sum())
    keep('AUC_predict_F_miss',Clusters(g.assign(y=1-g.F)).auc(g.blind))
    keep('AUC_predict_F_miss_given_other',Clusters(g.assign(y=1-g.F)).auc(g.blind,~y))
r=pd.DataFrame(rows,columns=['family','label',*fields])
r.to_csv(O/'posthoc.csv',index=False)
s=pd.DataFrame(joint,columns='family status level n F Q80 B soft Q120 net win lose'.split())
s.to_csv(O/'posthoc_cells.csv',index=False);print(s.to_string(index=False))
pd.DataFrame(blind,columns=['family','score',*fields]).to_csv(O/'matched_scores.csv',index=False)
print(r[r.label.isin(['oracle_Q80','oracle_Q80_minus_Q120','oracle_Q80_minus_always','oracle_Q80_minus_soft','composition_Q80','within_Q80','AUC_predict_F_miss','AUC_predict_F_miss_given_other','matched_AUC_blind_minus_weak'])].iloc[:,:5].round(5).to_string(index=False))
