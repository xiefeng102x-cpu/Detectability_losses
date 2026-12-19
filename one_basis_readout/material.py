"""Recreate the article tables and vector figures from paired records. No new sampling."""
from pathlib import Path
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
r=Path(__file__).resolve().parent
dest=r/'article/typeset';dest.mkdir(exist_ok=True)
def csv(name,key,folder='results'):
    return pd.read_csv(r/folder/(name+'.csv'),keep_default_na=False).set_index(key.split())
idx='family m '
P=csv('paired',idx+'metric','article')
S=csv('strata',idx+'stratum','article')
A=csv('actions',idx+'rule')
O=csv('bounds',idx+'set')
M=csv('comparator_rates',idx+'rule')
C=csv('comparison',idx+'rule reference')
U=csv('wide_bounds',idx+'broad set')
D=csv('loss',idx+'action')
REV=csv('reversals','family action')
st=csv('settings','family m')
families=['chain','ladder']
ms=[20,30,40]
allm=[(f,m) for f in families for m in ms]
def tag(f):return 'CX' if f=='chain' else 'CZ'
def row(f,m):return [tag(f),m]
def n(x,k=2):
    if abs(x)<.5*10**-k:x=0
    return f'{x:.{k}f}'
def num(x,k=2):return '$'+n(x,k)+'$'
def gain(x,h,k=2):return '$'+n(x,k)+r'\,('+n(h,k)+')$'
def ci(x,l,h,k=2):return '$'+n(x,k)+r'\;['+n(l,k)+', '+n(h,k)+']$'
def pt(x):return ci(x.value,x.lo,x.hi)
def diff(x):return ci(x.pp,x.lo,x.hi)
def table(name,header,rows):
    head=header.split('|')
    lines=[r'\begin{tabular}{l'+'r'*(len(head)-1)+r'}\toprule',' & '.join(head)+r'\\\midrule']
    for i,t in enumerate(rows):
        assert len(t)==len(head)
        if i and rows[i-1][0]=='CX' and t[0]=='CZ':lines.append(r'\addlinespace[3pt]')
        lines.append(' & '.join(str(z) for z in t)+r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    (dest/(name+'.tex')).write_bytes(('\n'.join(lines)+'\n').encode())
def a(f,m,k):return A.loc[f,m,k]
def p(f,m,k):return P.loc[f,m,k]
def c(f,m,k,other):return C.loc[f,m,k,other]
def b(f,m,k):return M.loc[f,m,k]
def o(f,m,k):return O.loc[f,m,k]
def s(f,m,k):return S.loc[f,m,k]
def gg(f,m):return a(f,m,'first_J63')
def controlled(f,m):return c(f,m,'first_J63','full')
def lower(g):return gain(g.pp,g.lower24)
for f,m in allm:
    h=gg(f,m)
    assert abs(h.rate-p(f,m,'first_J63').value)<1e-8
    assert abs(p(f,m,'low').value+p(f,m,'higher').value-p(f,m,'total').value)<1e-8
    assert abs(sum(s(f,m,g).contribution for g in ['basis','parity_only','sensitive'])-p(f,m,'total').value)<1.e-8
    assert abs(c(f,m,'first_J63','rand63').pp+c(f,m,'rand63','fixed63').pp-c(f,m,'first_J63','fixed63').pp)<1e-8
    assert abs(o(f,m,'original').upper6-float(pd.read_csv(r/'base/decision/results/directed.csv').query('family==@f and m==@m and group=="bound"').limit.iloc[0]))<1.e-8
table('main',r'Circuit|$m$|$Q_{153}$|$Q_{763}$|$J_{63}$|vs $Q_{153}$|vs $Q_{763}$',
 [row(f,m)+[num(a(f,m,'Q120').rate),num(b(f,m,'full').detection),num(gg(f,m).rate),gain(gg(f,m).delta_Q120,gg(f,m).lower48),lower(controlled(f,m))] for f,m in allm])
table('invariance',r'Circuit|$m$|All pilots|Invariant $k$|Invariant basis|Difference|$J_1$|$J_{21}$|$J_{63}$',
 [row(f,m)+[int(s(f,m,'all_invariant').total),int(s(f,m,'all_invariant').pilots),int(s(f,m,'basis').pilots),int(g.pilots),num(g.J1),num(g.J21),num(g.J63)] for f,m in allm for g in [s(f,m,'parity_only')]])
table('conditional',r'Circuit|$m$|Invariant basis|Invariant $k$, responsive basis|Responsive $k$',
 [row(f,m)+[ci(s(f,m,g).gain,s(f,m,g).lo,s(f,m,g).hi) for g in ['basis','parity_only','sensitive']] for f,m in allm])
table('rates',r'Circuit|$m$|$F$|$J_1$|$J_{21}$|$J_{63}$|$E_{21}$|$E_{63}$|$R_m$|$R_0$',
 [row(f,m)+[num(p(f,m,k).value) for k in ['F','J1','first_J21','first_J63']]+[num(b(f,m,k).detection) for k in ['energy_J21','energy_J63','rand63','fixed63']] for f,m in allm])
table('null',r'Circuit|$m$|$F$|$J_1$|$J_{21}$|$J_{63}$|$E_{21}$|$E_{63}$|$R_m$|$R_0$|$Q_{153}$|$Q_{763}$',
 [row(f,m)+[num(p(f,m,k+'_null').value) for k in ['F','J1','first_J21','first_J63']]+[num(b(f,m,k).null) for k in ['energy_J21','energy_J63','rand63','fixed63','Q120','full']] for f,m in allm])
table('reuse',r'Circuit|$m$|$J_1-F$|$J_{21}-J_1$|$J_{63}-J_{21}$|$J_{63}-J_1$',
 [row(f,m)+[pt(p(f,m,k)) for k in ['test','low','higher','total']] for f,m in allm])
table('basis',r'Circuit|$m$|Selection $G_m$|Withholding $L_m$|Net $J_{63}$|Net $E_{63}$',
 [row(f,m)+[diff(c(f,m,'first_J63','rand63')),ci(-l.pp,-l.hi,-l.lo),lower(c(f,m,'first_J63','fixed63')),lower(c(f,m,'energy_J63','fixed63'))] for f,m in allm for l in [c(f,m,'rand63','fixed63')]])
table('broad',r'Circuit|$m$|$J_{21}$|$J_{63}$|$E_{21}$|$E_{63}$|$E_{63}$ vs $Q_{763}$',
 [row(f,m)+[gain(a(f,m,k).delta_Q120,a(f,m,k).lower48) for k in ['first_J21','first_J63','energy_J21','energy_J63']]+[lower(c(f,m,'energy_J63','full'))] for f,m in allm])
table('bounds',r'Circuit|$m$|$F$|$J_{21}$|$J_{63}$|All three|Both rules|Wide pair',
 [row(f,m)+[num(o(f,m,k)[g],3) for k,g in [('original','upper6'),('first_J21','upper12'),('first_J63','upper12'),('first_all','upper36'),('both_all','upper36')]]+[num(U.loc[f,m,'wide','first_J63'].upper12,3)] for f,m in allm])
table('switch',r'Circuit|Focus|$L_{20}$|$C_{20}$|$L_{40}$|$C_{40}$|Reversals|Ordered',
 [[tag(f),label]+[num(D.loc[f,m,k][v]) for m in (20,40) for v in ['L','C']]+[int(REV.loc[f,k].strict),int(REV.loc[f,k].ordered)] for f in families for k,label in [('F','$F$'),('first_J21','$J_{21}$'),('first_J63','$J_{63}$')]])
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8.4,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':'#8396a4','text.color':'#172f45','axes.labelcolor':'#172f45','xtick.color':'#315061','ytick.color':'#19374a'})
blue='#194f7a';teal='#00786b';rust='#be5326'
def save(fig,k):
    fig.savefig(dest/(k+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(dest/(k+'.png'),dpi=160)
    plt.close(fig)
def axes(title,leg):
    fig=plt.figure(figsize=(7,2.63))
    panels=[]
    for i,x in enumerate([.079,.576]):
        ax=fig.add_axes([x,.215,.397,.504]);panels.append(ax)
        ax.set_ylim(-.57,2.57)
        ax.set_yticks([2,1,0],['20','30','40'])
        ax.tick_params(axis='y',length=0,pad=5);ax.tick_params(axis='x',length=3,pad=3)
        ax.set_axisbelow(True);ax.grid(axis='x',color='#d5e0e5',linewidth=.55)
        ax.set_ylabel('Pilot pairs',labelpad=3)
        fig.text(x-.07,.784,'ab'[i],weight='bold',fontsize=11)
        fig.text(x,.784,['CX chains','CZ ladders'][i],weight='bold',fontsize=9.6)
    fig.legend(handles=leg,ncol=len(leg),frameon=False,loc='upper center',bbox_to_anchor=(.51,1.01),columnspacing=2.3,handletextpad=.45,handlelength=1.4)
    fig.text(.52,.015,title,ha='center',fontsize=8.8)
    return fig,panels
def handle(label,col,m):
    return Line2D([0],[0],color=col,lw=1.3,label=label,marker=m,ms=5.1,mew=1.2,mfc='white' if m=='s' else col)
keys=[('J1',rust,'s'),('first_J21',teal,'o'),('first_J63',blue,'D')]
fig,panels=axes('Detection rate (%)',[handle(l,col,mk) for (k,col,mk),l in zip(keys,['One parity','One- and two-site parities','All parities'])])
for f,ax in zip(families,panels):
    ax.set_xlim(40,100);ax.set_xticks([40,50,60,70,80,90,100])
    for i,m in enumerate(ms):
        y=2-i
        ax.plot([p(f,m,'J1').value,p(f,m,'first_J63').value],[y,y],color='#aac0cc',lw=1.6,zorder=1)
        for key,col,mk in keys:
            t=p(f,m,key)
            ax.errorbar(t.value,y,xerr=[[t.value-t.lo],[t.hi-t.value]],color=col,marker=mk,ms=4.3,lw=1.3,mfc='white' if mk=='s' else col,mew=1.1,capsize=2.7,zorder=4)
            ax.text(t.value,y+(.28 if key!='first_J21' else -.31),n(t.value,1),ha='center',va='center',color=col,fontsize=7.45,weight='bold')
save(fig,'same')
fig,panels=axes('Gain over a random basis using all 120 pairs (percentage points)',[handle('First compatible basis',rust,'s'),handle('Largest pilot sum of squares',teal,'o')])
for f,ax in zip(families,panels):
    ax.set_xlim(-1.55,8.15);ax.set_xticks([0,2,4,6,8])
    ax.axvline(0,color='#385464',lw=.95,ls='--')
    for i,m in enumerate(ms):
        for k,off,col,mk in [('first_J63',.16,rust,'s'),('energy_J63',-.16,teal,'o')]:
            t=c(f,m,k,'fixed63')
            ax.errorbar(t.pp,2-i+off,xerr=[[t.pp-t.lo],[t.hi-t.pp]],marker=mk,ms=4.8,color=col,lw=1.3,mfc='white' if mk=='s' else col,mew=1.2,capsize=3)
save(fig,'choice')
print('All figures and tables written to',dest)
