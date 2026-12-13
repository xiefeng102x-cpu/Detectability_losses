"""Regenerate Fig. 5 and Tables S13-S14 after evaluating structural zeros."""
import os,sys,shutil,subprocess,hashlib
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import forecast_figures as plots
path=ROOT
raw=pd.read_csv(ROOT/'study/selection.csv')
raw=raw[raw.case!='omit'].copy()
# Binary symplectic propagation through the suffix. The exact zero class was
# also checked against a separate circuit-matrix implementation (zero_check.py).
def zero(row):
    a=int(row.edge)
    b=(a+1)%6
    x=[ch in 'XY' for ch in row.label]
    z=[ch in 'ZY' for ch in row.label]
    if row.case=='phase': return x[a]==x[b]
    ring=list(range(6))
    if row.cohort=='stress': ring.reverse()
    if row.case!='angle': ring=ring[ring.index(a)+1:]
    for i in reversed(ring):
        j=(i+1)%6
        x[j]^=x[i]; z[i]^=z[j]
    return (not x[a]) and not z[a if row.case=='angle' else b]
raw['zero']=[zero(r) for r in raw.itertuples()]
assert (raw.zero==raw.true_gap.abs().lt(1e-12)).all()
decisions=pd.concat([pd.read_csv(f) for p in ('test','stress') for f in (ROOT/'study').glob(p+'_*.csv')])
key=['cohort','seed','edge','case','rep','N','label']
d=raw.merge(decisions[key+['direction','focus','thin','adaptive','quad']],on=key,validate='1:1')
assert len(d)==10800
if not (ROOT/'review/zero_diagnostics.csv').is_file():
    subprocess.run([sys.executable,'-B',str(ROOT/'review/zero_check.py')],check=True)
matrix=pd.read_csv(ROOT/'review/zero_diagnostics.csv')
cross=d.merge(matrix[key+['zero']],on=key,validate='1:1')
assert len(cross)==3600 and (cross.zero_x==cross.zero_y).all()
d['correct']=((d.true_gap*d.direction)>0).astype(float).where(~d.zero)
d['paid_wins']=(~d.zero)&(d.paid>1)
d['true_top']=d.label==d.best
d.loc[d.zero,['true_gap','retention','ratio']]=0.
d.loc[d.zero,['paid','pilot_break_even']]=np.nan
d['wins']=d.ratio>1
for k in ('focus','thin','adaptive','quad'):d[k]=(d[k]<=.05).astype(int)
d.to_csv(path/'tables/diagnostic_rows.csv',index=False)
fields=['zero','true_top','correct','paid_wins','wins','focus','thin','quad','adaptive']
f=d.groupby(['cohort','N'])
x=f[fields].mean().join(f[['retention','paid','ratio']].median())
x.to_csv(path/'tables/selection_summary.csv')
h=d[d.N==80].groupby(['cohort','case'])[fields].mean()
h.to_csv(path/'tables/selection_by_case.csv')
d[d.N==80].groupby(['cohort','correct','wins'],dropna=False)[['focus','quad','thin']].agg(['mean','size']).to_csv(path/'tables/sign_selection.csv')
def texttable(name,rows):
    (path/'tables'/(name+'.tex')).write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows),encoding='utf-8')
levels={'test':'Internal','stress':'Transfer'}
cases={'weak':'CX low','middle':'CX mid','strong':'CX high','phase':'ZZ phase','angle':'Angle'}
texttable('selection',[[title,(n+40)*600//1000,int(round(r.zero*1800))]+[f'{r[k]:.3f}' for k in ('true_top','correct','retention','paid','ratio','paid_wins','wins')] for c,title in levels.items() for n in [40,80,160] for r in [x.loc[c,n]]])
texttable('strength',[[title,label,int(round(w.zero*360))]+[f'{w[k]:.3f}' for k in ('true_top','correct','paid_wins','wins')]+[f'{w.focus-w.thin:+.3f}',f'{w.adaptive-w.quad:+.3f}'] for c,title in levels.items() for j,label in cases.items() for w in [h.loc[c,j]]])
for k in levels:
    s=d[(d.cohort==k)&(d.N==80)]
    print(k,len(s),s.zero.sum(),s.correct.sum(),s.correct.count(),s.paid_wins.sum(),s.wins.sum())
    assert s.zero.sum()==(367 if k=='test' else 145)
    assert s.paid_wins.sum()==(1420 if k=='test' else 1637)
    assert s.correct.sum()==(1283 if k=='test' else 1595)
plots.F=path/'figures'
fig,a,b=plots.canvas('a   Internal validation','b   Joint transfer shift',3.22)
for ax,cohort in zip([a,b],levels):
    t=d[(d.cohort==cohort)&(d.N==80)]
    g=t[~t.zero]
    threshold=1/g.paid
    line=np.linspace(0,1,200)
    ax.fill_between(line,line,1,color='#E7F5EE')
    ax.plot(line,line,color=plots.ink,ls='--',lw=1)
    for flag,c,m in [(1,plots.blue,'o'),(0,plots.rust,'x')]:
        take=g.correct==flag
        ax.scatter(threshold[take],g.retention[take],color=c,alpha=.32 if flag else .65,
                   lw=.55,marker=m,s=8 if flag else 13)
    ax.text(.98,.88,f'{int(t.zero.sum())} zeros\nexcluded',va='top',ha='right',fontsize=7.4,bbox=dict(facecolor='white',alpha=.97,edgecolor='none',pad=1.5),
            transform=ax.transAxes,color=plots.ink)
    ax.set(xlim=(0,1.52),ylim=(-.03,1.07),xticks=[0,.3,.6,.9,1.2,1.5],
           xlabel='Required retention after pilot cost',ylabel='Selected signal fraction')
plots.save(fig,'breakeven')
