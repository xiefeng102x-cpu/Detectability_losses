"""Check revised S14, main Table 4 and null counts directly against the ledgers."""
from pathlib import Path
import hashlib,re,csv
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]
D=R/'review'
P=R/'author_revision' if (R/'author_revision').exists() else R
if not (P/'supplement.tex').exists() or not (P/'main.tex').exists():
    print('Skipping TeX table cross-check (manuscript TeX files are excluded in the code-only repository).')
    raise SystemExit(0)
s=(P/'supplement.tex').read_text(encoding='utf8')
m=(P/'main.tex').read_text(encoding='utf8')
rows=[]
def ck(tag,actual,expected,tol=0):
    actual=np.array(actual,dtype=float)
    expected=np.array(expected,dtype=float)
    err=np.max(abs(actual-expected))
    assert actual.shape==expected.shape and err<=tol+1e-12,(tag,actual,expected)
    rows.append([tag,'PASS',len(actual),float(err),tol])
def numbers(x):
    return [float(i) for i in re.findall(r'[+-]?\d+(?:\.\d+)?',x.replace(',','').replace('$',''))]
summary=pd.read_csv(D/'p0_checked.csv')
lines=[x for x in m[m.index(r'\label{tab:p0}'):].split(r'\end{tabular}')[0].splitlines() if x.startswith(r'\texttt')]
assert len(lines)==len(summary)==11
for line,row in zip(lines,summary.itertuples()):
    assert row.method in line.replace(r'\_','_')
    expected=list(row[2:9])
    ck('T4 '+row.method,numbers(line.split('&',1)[1]),expected[:3] if row.method=='full_quad' else expected,.0005)
lines=(P/'tables/nullplus.tex').read_text().splitlines()
assert len(lines)==11
for line,r in zip(lines,summary.itertuples()):
    assert r.method in line.replace(r'\_','_')
    ck('S16 '+r.method,numbers(line.split('&',1)[1]),[r.orig_count,r.orig_rate,r.new_count,r.new_rate],.0005)
if r'\section{Sensitivity to the distribution' in s:
    by=pd.read_csv(D/'policy_by_shift.csv',keep_default_na=False).set_index(['cohort','shift'])
    mo=pd.read_csv(D/'mix_sensitivity.csv',keep_default_na=False).set_index(['cohort','mix'])
    mat=s.split(r'\section{Sensitivity to the distribution')[1]
    for key,k in zip(['CX low','CX mid','CX high','ZZ phase','Angle','Total','Matched null'],['weak','middle','strong','phase','angle','all','clean']):
        v=next(line for line in mat.splitlines() if line.startswith(key+'&'))
        ck('S17 '+k,numbers(v.split('&',1)[1]),[q for cohort in ['test','stress'] for q in by.loc[(cohort,k),['fullQ','freshQ','adapt','net']]])
    lines=[line for line in mat.splitlines() if '&Five&' in line or '&Four&' in line]
    for v,(c,k) in zip(lines,[('test','all'),('test','no_phase'),('stress','all'),('stress','no_phase')],strict=True):
        tab=v.split('&',2)[2].replace(r'\,','').replace(']','').replace('[','').replace(',',' ')
        ck('S18 '+c+' '+k,numbers(tab),mo.loc[(c,k),['Q','HistQuad','Q_minus_H','low','high']]*100,.005)
    for c,val in [('test',13.9),('stress',3.2)]:
        q=mo.loc[(c,'no_phase'),'Q_minus_H']
        ck('Phase threshold '+c,[val],[-100*q/(mo.loc[(c,'phase'),'Q_minus_H']-q)],.05)
    ac=pd.read_csv(D/'policy_by_choice.csv').set_index(['cohort','choice'])
    for k,v in [('focus',[4.99,9.24]),('quadratic',[-11.03,-10.74])]:
        ck('Decision gap '+k,v,100*ac.loc[('test',k),['delta_pred','delta_obs']],.005)
    pc=pd.read_csv(D/'policy_comparison.csv').set_index(['cohort','u','v'])
    for c,k,z in [('test','adapt9',[.44,-.26,1.15]),('test','soft_quad',[-1.44,-3.12,.24]),('stress','adapt9',[.17,-.14,.47]),('stress','soft_quad',[-.17,-1.20,.86]),('stress','fresh_quad',[.83,.18,1.48]),('stress','full_quad',[-5.78,-7.34,-4.22]),('test','full_quad',[-7.33,-9.87,-4.79])]:
        ck('A vs '+k+' '+c,z,100*pc.loc[(c,'adapt',k)].values,.005)
    bb=pd.read_csv(D/'pauli81_best.csv')
    b=bb[bb.case=='compile']
    ck('81 settings',[.540,.347],b[['local_over_Q','Z_over_Q']].median(),.0005)
    q=b[b.seed==9108].iloc[0]
    ck('9108',[92.9,11.1],[q.pairs/q.noisy_Z*100,q.pairs_over_local*100],.05)
    data=pd.read_csv(D/'r1_moments.csv').query("case=='all'").set_index('cohort')
    ck('Moments',[15,23,1415],[data.loc['test','R_changes'],data.loc['stress','R_changes'],data.loc['test','strict_exact']])
for name in ['main','supplement']:
    log=(P/f'work/build/{name}.log')
    if log.exists():
        assert not any(k in log.read_text(errors='ignore') for k in ('Overfull','undefined','multiply defined','LaTeX Warning'))
pd.DataFrame(rows,columns=['item','status','entries','max_error','tolerance']).to_csv(D/'revision_checks.csv',index=False)
print('PASS',len(rows),'groups',sum(r[2] for r in rows),'fields')
