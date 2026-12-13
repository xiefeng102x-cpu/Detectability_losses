"""Frozen plan endpoints, design validation and retrospective diagnostics."""
from prospective import OUT,ROOT,CASES,FIXED,SPLIT,FITS,FEATURES,predict,SIZES,sha
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import roc_auc_score
from analysis import tex,TAB
from pathlib import Path
import sys

def criteria(vals,confidence=.975):
    vals=np.asarray(vals)
    assert len(vals)==20
    a=t.ppf(.5+confidence/2,19)*np.std(vals,ddof=1)/np.sqrt(20)
    return float(vals.mean()),float(vals.mean()-a),float(vals.mean()+a)

def dec(x): return f'{x:.3f}'
def read(cohort):
    lock=json.loads((OUT/'frozen.json').read_text())
    assert lock['plan']==sha(ROOT/'PLAN.md') and lock['source']==sha(ROOT/'code'/'prospective.py')
    for k,v in lock['training'].items(): assert sha(OUT/f'dev_{k}.csv')==v
    data=pd.concat([pd.read_csv(OUT/f'{cohort}_{i}.csv',float_precision='round_trip') for i in FITS[cohort]],ignore_index=True)
    assert len(data)==len(FITS[cohort])*3*7*6*3 and set(data.cohort)=={cohort}
    assert set(data.edge)==({0,2,4} if cohort=='dev' else {1,3,5}) and set(data.case)==set(CASES)
    assert set(data.seed)==set(FITS[cohort]) and set(data.rep)==set(range(6))
    assert set(data.N)==set(SIZES) and (data['T']==600*(data.N+40)).all()
    assert not data.duplicated(['seed','edge','case','rep','N']).any()
    assert data.groupby(['seed','edge','case','rep'])[FEATURES+['label','direction']].nunique().max().max()==1
    columns=FIXED+SPLIT
    if cohort!='dev':
        columns+=['adaptive']
        for n in SIZES:
            z=data[data.N==n]
            pred=[predict(lock,n,f) for f in z[FEATURES].to_numpy()]
            assert np.max(abs(np.array([q[0] for q in pred])-z[['pr_'+s for s in SPLIT]].to_numpy()))<1e-11
            assert list(z.action)==[q[1] for q in pred]
            assert (np.where(z.action=='focus',z.focus,z.broad)==z.adaptive).all()
        data['pr_select']=data[['pr_focus','pr_broad']].max(axis=1)
        data['base']=data.N.map({n:lock['models'][str(n)]['focus'][0] for n in SIZES})
    p=data[columns].to_numpy()
    assert (p>0).all() and (p<=1).all() and np.max(abs(251*p-np.rint(251*p)))<1e-9
    data[columns]=(p<=.05).astype(int)
    if cohort!='dev':
        data['brier']=(data.pr_focus-data.focus)**2
        data['constant']=(data.base-data.focus)**2
        data['plug']=(data.naive-data.focus)**2
        data['improvement']=data.constant-data.brier
        data['advantage']=data.adaptive-data[lock['winner']]
        data['allocation']=data.focus-data.thin
        data['use_focus']=(data.action=='focus').astype(float)
    return data

def base_summary():
    dev=read('dev')
    lock=json.loads((OUT/'frozen.json').read_text())
    ordinary=CASES[1:-1]
    f=dev[dev.case.isin(ordinary)].groupby('T')[FIXED].mean()
    assert f.mean().idxmax()==lock['winner']
    print('Development\n',f.round(3).to_string())
    f.to_csv(TAB/'development.csv')
    p=pd.concat([read(k) for k in ['test','stress']])
    a=p[p.case.isin(ordinary)].copy()
    methods=FIXED+SPLIT+['adaptive']
    terms=methods+['pr_focus','naive','pr_select','brier','constant','plug','improvement','advantage','use_focus','allocation']
    model=a.groupby(['cohort','T','seed'])[terms].mean()
    model.to_csv(TAB/'heldout_by_fit.csv')
    summary=model.groupby(level=[0,1]).mean()
    print('All results\n',summary.round(4).to_string())
    summary.to_csv(TAB/'heldout_summary.csv')
    c={'test':'Internal','stress':'Transfer'}
    def label(k): return c[k]
    primary=[]
    rows=[]
    forecast=[]
    for k in ['test','stress']:
        for n in SIZES:
            T=600*(n+40)
            z=a[(a.cohort==k)&(a.N==n)]
            w=summary.loc[k,T]
            rows.append([label(k),T//1000]+[dec(w[m]) for m in methods])
            forecast.append([label(k),T//1000]+[dec(w[m]) for m in ['focus','pr_focus','brier','constant','plug']]+[dec(roc_auc_score(z.focus,z.pr_focus)),dec(w.use_focus)])
            for s in ['improvement','advantage','allocation']:
                lo=criteria(model.loc[k,T][s],.975 if k=='test' and n==80 and s!='allocation' else .95)
                primary.append([k,T,s,*lo])
                if n==80: print(k,s,lo)
    tex('prospective',rows)
    tex('forecast',forecast)
    pd.DataFrame(primary,columns=['cohort','T','estimand','mean','low','high']).to_csv(TAB/'intervals.csv',index=False)
    z=p[p.N==80].groupby(['cohort','case'])[methods+['pr_focus','use_focus']].mean()
    print('Conditions\n',z.round(3).to_string())
    z.to_csv(TAB/'families.csv')
    alt={'weak':'CX low','middle':'CX mid','strong':'CX high','phase':'ZZ phase','angle':'Angle','omit':'Omitted','clean':'Null'}
    tex('families',[[label(k),alt[j]]+[dec(z.loc[k,j][m]) for m in methods] for k in ['test','stress'] for j in CASES])
    nulls=p[p.case=='clean'].groupby(['cohort','T'])[methods].mean()
    print('Nulls\n',nulls.round(3).to_string())
    tex('nulls',[[label(k),T//1000]+[dec(w[m]) for m in methods] for (k,T),w in nulls.sort_index(ascending=[False,True]).iterrows()])
    reliability=[]
    for (k,n),g in a.groupby(['cohort','N']):
        for i in range(5):
            h=g[np.minimum(4,(5*g.pr_focus).astype(int))==i]
            if len(h)>0: reliability.append([k,n,i,len(h),h.pr_focus.mean(),h.focus.mean()])
    pd.DataFrame(reliability,columns=['cohort','N','bin','count','forecast','observed']).to_csv(TAB/'reliability.csv',index=False)
    out=[]
    for k in ['test','stress']:
        for h,dt in [('alt',a[a.cohort==k]),('null',p[(p.cohort==k)&(p.case=='clean')])]:
            chosen=dt[dt.pr_select>=.8].sort_values('N').drop_duplicates(['seed','edge','case','rep'])
            chosen.to_csv(TAB/f'budget_{k}_{h}.csv',index=False)
            counts=[int((chosen.N==n).sum()) for n in SIZES]
            out.append([label(k),h]+counts+[len(dt)//3-len(chosen),dec(3*len(chosen)/len(dt)),dec(chosen.adaptive.mean()) if len(chosen) else '--'])
            print('budget',k,h,out[-1],'mean target',chosen.pr_select.mean(),'mean spend',chosen['T'].mean())
    tex('recommended',out)
    return p

def diag(p):
    s=pd.read_csv(OUT/'selection.csv')
    assert len(s)==40*3*6*6*3
    a=p[p.case!='clean'].merge(s,on=['cohort','seed','edge','case','rep','N','label'],validate='1:1')
    assert len(a)==len(s)
    a=a[a.case!='omit'].copy()
    a['paid_wins']=(a.paid>1).astype(int)
    a['wins']=(a.ratio>1).astype(int)
    a['true_top']=(a.label==a.best).astype(int)
    a['break_test']=(40/(40+a.N)<a.pilot_break_even)
    assert (a.break_test==(a.ratio>1)).all()
    a['realized']=a.focus-a.thin
    variables=['true_top','correct','paid_wins','wins','focus','thin','quad','adaptive']
    b=a.groupby(['cohort','N'])
    x=b[variables].mean().join(b[['retention','paid','ratio']].median())
    x.to_csv(TAB/'selection_summary.csv')
    print('Selection\n',x.round(3).to_string())
    tex('selection',[[{'test':'Internal','stress':'Transfer'}[k],600*(n+40)//1000]+
                     [dec(r[m]) for m in ['true_top','correct','retention','paid','ratio','paid_wins','wins']] for (k,n),r in x.sort_index(ascending=[False,True]).iterrows()])
    h=a[a.N==80].groupby(['cohort','case'])[variables].mean()
    h.to_csv(TAB/'selection_by_case.csv')
    cases=['CX low','CX mid','CX high','ZZ phase','Angle']
    tex('strength',[[label,cases[i]]+[dec(h.loc[k,c][col]) for col in ('true_top','correct','paid_wins','wins')]+
        [f"{h.loc[k,c]['focus']-h.loc[k,c]['thin']:+.3f}",f"{h.loc[k,c]['adaptive']-h.loc[k,c]['quad']:+.3f}"] for k,label in [('test','Internal'),('stress','Transfer')] for i,c in enumerate(CASES[1:-1])])
    print('Selection by case\n',h.round(3).to_string())
    a[a.N==80].groupby(['cohort','correct','wins'])[['focus','quad','thin']].agg(['mean','size']).to_csv(TAB/'sign_selection.csv')
    return a

def interface():
    j=pd.read_csv(OUT/'contrast.csv')
    assert len(j)==24
    for case in ['compile','phase']:
        x=j[j.case==case].drop(columns=['seed','case'])
        print('Contrast',case,x.median().to_dict(),(x.div(x.quantum,axis=0)).median().to_dict())
    q=pd.read_csv(OUT/'asym.csv')
    assert len(q)==12*4*3*60 and not q.duplicated(['seed','mode','T','rep']).any()
    assert (160*q.shots*np.where(q['mode'].isin(['both','cross']),2,1)==q['T']).all()
    q[['null','alt']]=(q[['null','alt']]<=.05).astype(int)
    x=q.groupby(['mode','T'])[['null','alt']].mean()
    print(x.round(4).to_string())
    tex('asym',[[n//1000]+[dec(x.loc[k,n][key]) for k in ['raw','cross','mask','both'] for key in ['null','alt']] for n in [8000,32000,160000]])
    x.to_csv(TAB/'asymmetric.csv')

if __name__=='__main__':
    p=base_summary()
    interface()
    if '--initial' not in sys.argv: diag(p)

