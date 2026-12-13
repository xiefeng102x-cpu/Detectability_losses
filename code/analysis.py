"""Check the simulation ledgers, aggregate within circuit and construct the LaTeX tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from scipy.stats import t,spearmanr
from moments import hits
import sim
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
TAB=ROOT/'tables'
TAB.mkdir(exist_ok=True)
names=['assigned','reuse','compact','fixed','shadow','hit','derand','paired']
lab=['Greedy, assigned','Greedy, reused','Compact cover','15 settings','Random, inverse','Random, hits','Derandomized','15 settings, paired']
end=r' \\'
def tex(key,rows):
    (TAB/(key+'.tex')).write_text('\n'.join(' & '.join(map(str,r))+end for r in rows)+'\n',encoding='utf8')
def load(pattern,num,keys,cols):
    files=sorted(DATA.glob(pattern))
    d=pd.concat([pd.read_csv(f,keep_default_na=False) for f in files],ignore_index=True)
    assert len(d)==num and not d.duplicated(keys).any()
    x=d[cols].to_numpy()
    assert x.min()>0 and x.max()<=1 and np.max(np.abs(251*x-np.round(251*x)))<1e-8
    d[cols]=(d[cols]<=.05).astype(int)
    return d

def loadall():
    keys=['n','seed','edge','rep','method','N']
    c=['null','alt']
    v=pd.concat([load('vqc*.csv',6720,keys,c),load('derand*.csv',720,keys,c)],ignore_index=True)
    assert (2*v.N*v.B==160000).all()
    assert (v.groupby(['n','seed','edge','method','N']).size()==5).all()
    assert (v.edge<v.n-1).all()
    z=load('xxz*.csv',8640,['seed','B','rep','case'],['single','parity','hist','oracle','energy','oa'])
    r=load('match*.csv',17280,['seed','p','B','mode','rep'],c)
    assert (r.shots*np.where(r['mode'].isin(['cross','bias']),2,1)==r.B).all()
    m=pd.read_csv(DATA/'moments.csv')
    assert len(m)==1200
    m=m.merge(v.groupby(['n','seed','edge','N','method']).alt.mean().reset_index(),validate='1:1')
    assert len(m)==1200
    inst=[]
    for path in sorted(DATA.glob('xxz*.json')):
        a=json.loads(path.read_text())
        j,k,l,tv,aff=a['project']['compile']['ZZZZ']
        assert a['project']['phase']['ZZZZ'][3]<1e-12
        assert j<=k+1e-12 and k<=l+1e-12 and l<=tv+1e-12 and tv**2<=l+1e-12
        assert 1-l-1e-12<=aff<=np.sqrt(1-l)+1e-12
        inst.append([a['seed'],a['null']['cx'],a['compile']['cx']]+
            [a['compile'][key]-a['null'][key] for key in ['ideal','gate','measured']]+
            [j,k,l,j/l,k/l,tv,1-a['null']['fidelity'],a['optimum']-a['E0']])
    df=pd.DataFrame(inst,columns=['seed','cx0','cx1','ideal','gate','measured','J1','J2','J','r1','r2','tv','infid','res'])
    df['linear_cost_ratio']=df.J2*(1-df.J1)/(df.J1*(1-df.J2))
    print('Median cost ratio',df.linear_cost_ratio.median())
    return v,z,r,m,df

def summarize(v,z,r,m,df):
    by=v.groupby(['n','N','method','seed'])[['null','alt']].mean()
    pooled=by.groupby(level=[0,1,2]).mean()
    xz=z.drop(columns='rep').groupby(['case','B','seed']).mean()
    xr=r.groupby(['p','B','mode','seed'])[['null','alt']].mean()
    zmeans=xz.groupby(level=[0,1]).mean()
    rmeans=xr.groupby(level=[0,1,2]).mean()
    for key,frame in [('classifier',by),('xxz',xz),('calibration',xr),('instances',df.set_index('seed'))]:
        frame.to_csv(TAB/(key+'.csv'))
    x=df[['r1','r2','tv','infid','res']]
    print(x.agg(['min','median','max']).to_string())
    print('cx and deltas',df.iloc[:,1:6].median().to_dict())
    print('diag',m.groupby(['n','N','method']).apply(lambda g:spearmanr(g.score,g.alt).statistic,include_groups=False).round(3))
    def cells(x): return [f'{i:.3f}' for i in x]
    sets=json.loads((DATA/'derand.json').read_text())
    rows=[]
    for i,k in enumerate(names):
        vals=[lab[i]]
        for n in [6,8]:
            terms=[6*n-3,6*n-3,12 if n==6 else 13,15,'random','random',len(set(sets[str(n)])),15]
            vals.extend([terms[i]]+cells(pooled.loc[n,80,k]))
        rows.append(vals)
    tex('vqc',rows)
    tex('xxz',[[{'null':'Matched null','phase':'Phase','compile':'Compilation','drift':'Drift'}[k],B]+
                cells(zmeans.loc[k,B]) for k in ('null','phase','compile','drift') for B in (50,200,1000)])
    tex('match',[[{'raw':'Raw','known':'Known rates','cross':'Cross-calibrated','bias':'Biased calibration'}[k],B]+
            cells(rmeans.loc[.01,B,k])+cells(rmeans.loc[.02,B,k]) for k in ['raw','known','cross','bias'] for B in (50,200,1000)])
    tex('instances',[[int(t.seed),int(t.cx0),int(t.cx1)]+[f'{a:+.4f}' for a in (t.ideal,t.gate,t.measured)]+
        [f'{1000*t.J:.3f}',f'{100*t.r1:.2f}',f'{100*t.r2:.2f}'] for t in df.itertuples()])
    tex('allocation',[[N,80000//N]+sum([cells(pooled.loc[8,N,k])+[f'{m[(m.n==8)&(m.N==N)&(m.method==k)].score.median():.2f}'] for k in ('fixed','paired')],[]) for N in [20,40,80]])
    edges=v[v.N==80].groupby(['n','edge','method']).alt.mean().unstack()[names]
    tex('edges',[[n,str(j)+'--'+str(j+1)]+cells(row) for (n,j),row in edges.iterrows()])
    out=[]
    def compare(label,x):
        assert len(x)==12
        d=x.mean()
        se=x.std(ddof=1)/np.sqrt(12)
        out.append([label,d,se,int((x>0).sum()),int((x<0).sum())])
    compare('XXZ, parity vs singles, 50',xz.loc['compile',50].parity-xz.loc['compile',50].single)
    compare('XXZ, parity vs histogram, 50',xz.loc['compile',50].parity-xz.loc['compile',50]['hist'])
    compare('Drift, matched vs raw, 200 (null)',xr.loc[.02,200,'cross'].null-xr.loc[.02,200,'raw'].null)
    compare('Drift, matched vs known, 50 (alt.)',xr.loc[.02,50,'cross'].alt-xr.loc[.02,50,'known'].alt)
    for n in (6,8):
        for a,b in [('reuse','assigned'),('fixed','shadow'),('fixed','derand'),('fixed','compact'),('paired','fixed')]:
            compare(f'{n}q, {a} vs {b}',by.loc[n,80,a].alt-by.loc[n,80,b].alt)
    compare('8q, fixed, 80 vs 20 rows',by.loc[8,80,'fixed'].alt-by.loc[8,20,'fixed'].alt)
    crit=t.ppf(1-.025/len(out),11)
    print('Bonferroni t',crit)
    def interval(d,se,c):
        return f'\\([{d-c*se:+.3f},{d+c*se:+.3f}]\\)'
    rows=[]
    for key,d,se,a,b in out:
        line=[key,f'\\({d:+.3f}\\)',interval(d,se,t.ppf(.975,11)),interval(d,se,crit),f'{a}/{b}']
        print(*line)
        rows.append(line)
    tex('contrasts',rows)
    rows=[]
    for n in (6,8):
        for k,h in list(hits(n).items())[:5]:
            t2=h[n*3:]
            assert min(h)>0
            g=m[(m.n==n)&(m.N==80)&(m.method==k)]
            rows.append([n,k,min(t2),f'{np.median(t2):.0f}',max(t2),f'{g.score.median():.2f}',f'{g.input_share.median():.3f}',f'{spearmanr(g.score,g.alt).statistic:.2f}'])
    tex('hits',rows)
    print(rows)
    tex('covers',[[i+1]+[r'\texttt{'+b[i]+'}' if i<len(b) else '--' for b in
          [sim.build_overlapping_tomography_bases(4),sim.build_overlapping_tomography_bases(6),
          sim.build_overlapping_tomography_bases(8)]+list(json.loads((DATA/'covers.json').read_text()).values())] for i in range(15)])
    print('VQC, XXZ, calibration, moments',len(v),len(z),len(r),len(m))
if __name__=='__main__':
    summarize(*loadall())

