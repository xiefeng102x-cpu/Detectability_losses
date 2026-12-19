"""Generate all numeric TeX tables directly from the analysis outputs."""
import os
from pathlib import Path
import pandas as pd,numpy as np
os.chdir(Path(__file__).resolve().parent)
out=Path('results/tables');out.mkdir(parents=True,exist_ok=True)
def data(name):return pd.read_csv('results/'+name+'.csv',keep_default_na=False)
def at(name,keys):return data(name).set_index(keys.split())
def f(x,d=2):return f'{float(x):.{d}f}'
def p(x):return f'{float(x):+.2f}'
def ci(x,l,h):return '$'+f(x)+r'\;['+f(l)+','+f(h)+']$'
def pair(x,l):return '$'+f(x)+r'\;('+f(l)+')$'
def interval(l,h):return '$['+f(l)+','+f(h)+']$'
def tab(name,cols,lines,align=None):
 n=len(cols);align=align or 'l'+'r'*(n-1)
 s=[r'\begin{tabular}{'+align+r'}\toprule',' & '.join(cols)+r'\\ \midrule']
 prev=None
 for v in lines:
    assert len(v)==n,(name,v)
    if prev=='CX' and v[0]=='CZ':s.append(r'\addlinespace[3pt]')
    s.append(' & '.join(str(x) for x in v)+r'\\')
    prev=v[0]
 s.append(r'\bottomrule\end{tabular}')
 (out/(name+'.tex')).write_bytes(('\n'.join(s)+'\n').encode())
rate=at('rates','family m action')
contrast=at('contrasts','family m contrast')
dual=at('dual_readout','family case')
hist=at('newhist','family m')
uc=at('upper','family m rule')
strata=at('strata','family m group')
cond=at('conditional','family m group')
mix=at('mixture','family m case group')
menu=at('menus','family m action')
geom=at('geometry','family m rule')
fam=['CX','CZ'];ms=(20,30,40)
designs=[(k,m) for k in fam for m in ms]
def get(k,m,key):return rate.loc[k,m,key]
def power(k,m,key):return f(get(k,m,key).power)
def comp(k,m,key):return contrast.loc[k,m,key]
def line(k,m,name):
 t=comp(k,m,name);return ci(t.delta,t.lo,t.hi)
def value(x):return '$'+p(x)+'$'
headers=['Circuit','$m$']
def signed_ci(k,m,q):
 a=comp(k,m,q)
 return '$'+p(a.delta)+r'\;['+f(a.lo)+','+f(a.hi)+']$'
for k,m in designs:
 assert abs(comp(k,m,'J63-Rm').delta+comp(k,m,'Rm-R0').delta-comp(k,m,'J63-R0').delta)<1e-8
tab('choice',['Family','$m$',r'$G_m$',r'$L_m$',r'$G_m-L_m$',r'$J_{63}-D_{63}$',r'$E_{63}-D_{63}$'],[
 [k,m,f(comp(k,m,'J63-Rm').delta),f(-comp(k,m,'Rm-R0').delta),value(comp(k,m,'J63-R0').delta),signed_ci(k,m,'J63-dual'),signed_ci(k,m,'E63-dual')] for k,m in designs])
choice=out/'choice.tex'
choice.write_bytes(choice.read_bytes().replace(b'Family &',rb' & & \multicolumn{3}{c}{Random basis} & \multicolumn{2}{c}{Fixed pair of bases}\\ \cmidrule(lr){3-5}\cmidrule(lr){6-7} Family &'))
tab('rates',headers+['$F$','$J_1$','$J_{21}$','$J_{63}$','$E_{21}$','$E_{63}$','$R_m$','$R_0$','$Q_{153}$','$Q_{763}$'],
 [[k,m,*[power(k,m,q) for q in 'F J1 J21 J63 E21 E63 Rm R0 Q153 Q763'.split()]] for k,m in designs])
tab('null',headers+['$F$','$J_1$','$J_{21}$','$J_{63}$','$E_{21}$','$E_{63}$','$R_m$','$R_0$','$Q_{153}$','$Q_{763}$'],
 [[k,m,*[f(get(k,m,q).fpr) for q in 'F J1 J21 J63 E21 E63 Rm R0 Q153 Q763'.split()]] for k,m in designs])
tab('reuse',headers+['$J_1-F$','$J_{21}-J_1$','$J_{63}-J_{21}$','$J_{63}-J_1$'],
 [[k,m,*[line(k,m,q) for q in 'J1-F J21-J1 J63-J21 J63-J1'.split()]] for k,m in designs])
tab('strata',headers+['All trials','Invariant $k$','$r=0$','Invariant $k$, $r>0$','$J_1$','$J_{63}$','Contribution'],
 [[k,m,sum(int(strata.loc[k,m,a].pilots) for a in ['all blind','one blind','neither']),int(strata.loc[k,m,'all blind'].pilots+s.pilots),int(strata.loc[k,m,'all blind'].pilots),int(s.pilots),f(s.J1),f(s.J63),f(s.contribution)]
 for k,m in designs for s in [strata.loc[k,m,'one blind']]])
tab('conditional',headers+['Invariant basis','Invariant $k$, responsive basis','Responsive $k$'],
 [[k,m,*[ci(u.delta,u.lo,u.hi) for q in ['all blind','one blind','neither'] for u in [cond.loc[k,m,q]]]] for k,m in designs])
tab('hist',headers+['$U_{21}$','$H_{63}$','Null $U_{21}$','Null $H_{63}$','$H_{63}-U_{21}$','$J_{63}-H_{63}$'],
 [[k,m,f(h.U),f(h.H),f(h.Ufpr),f(h.Hfpr),ci(h['H-U'],h.lo,h.hi),ci(h['J-H'],h.lo2,h.hi2)] for k,m in designs for h in [hist.loc[k,m]]])
tab('dual',['Circuit','Change','$D_{21}$','$D_{63}$','$D_{63}-D_{21}$ (points)','Circuits with gain'],
 [[k,('All' if j<0 else 'Null' if j==0 else j),f(a.D21),f(a.D63),ci(a.delta,a.low,a.high),int(a.wins) if j else '---'] for k in fam for j in [-1,1,2,3,4,5,0] for a in [dual.loc[k,j]]])
tab('fixed',['Circuit','ZZZZZZ','XXXXYY','Dual','Random','Random histogram'],
 [[k,*[f(u.power)+' / '+f(u.fpr) for q in ['Z','X2','dual','R0','hist'] for u in [get(k,20,q)]]] for k in fam])
tab('limits',headers+['Rule','Difference','95\\% interval','$L_{48}$','$U_{12}$','$U_{48}$'],
 [[w.family,w.m,'$'+w.rule[0]+'_{63}$',value(w.delta),interval(w.lo,w.hi),value(w.lower48),value(w.upper12),value(w.upper48)] for w in data('upper').itertuples()])
tab('random',headers+['Choice $G_m$','Withholding $L_m$','$J_{63}-R_0$','$E_{63}-R_0$'],
 [[k,m,line(k,m,'J63-Rm'),ci(-u.delta,-u.hi,-u.lo),*[pair(a.delta,a.lower24) for q in ('J63-R0','E63-R0') for a in [comp(k,m,q)]]] for k,m in designs for u in [comp(k,m,'Rm-R0')]])
tab('broad',headers+['$J_{63}-Q_{153}$','$E_{63}-Q_{153}$','$J_{63}-Q_{763}$','$E_{63}-Q_{763}$'],
 [[k,m,*[pair(a.delta,a.lower48 if '153' in q else a.lower24) for q in ['J63-Q153','E63-Q153','J63-Q763','E63-Q763'] for a in [comp(k,m,q)]]] for k,m in designs])
tab('mixture',['Circuit','Subset','$J_{63}-J_1$','$J_{63}-Q_{763}$','$E_{63}-\\mathrm{Dual}$'],
 [[k,('Only ' if group=='only' else 'Omit ')+str(j),*[ci(a[q],a[q+'_lo'],a[q+'_hi']) for q in ['J63-J1','J63-Q763','E63-dual']]] for k in fam for j in range(1,6) for group in ['only','omit'] for a in [mix.loc[k,20,j,group]]])
tab('bounds',headers+['$F$','$J_{21}$','$J_{63}$','First rule','Both rules','Wide pair'],
 [[k,m,*['$'+f(menu.loc[k,m,q].upper,3)+'$' for q in ('F','J21','J63','first','both','wide')]] for k,m in designs])
tab('energy',['Family','Masks','Settings','Low retained','High retained','High signal','High count','Ratio'],
 [[u.family,u.n,f'{u.count:,}',*[f(100*v,1) for v in (u.low,u.high,u.signed_share,u.active_weight_fraction)],f(u.per_mask_ratio)] for u in data('newenergy').itertuples()])
from model import bases
s=pd.read_csv('records/support.csv')
b=s[s['rank']==0].groupby(['seed','basis']).size()
def blind(i):
 return [r'\texttt{'+bases[i]+'}',*[b.get((k,i),0) for k in (281700,281900)]]
tab('blind',['Basis','CX','CZ']*3,[[*blind(i),*blind(i+5),*blind(i+10)] for i in range(5)],'lrr@{\\quad}lrr@{\\quad}lrr')
print('Generated',len(list(out.glob('*.tex'))),'tables')
