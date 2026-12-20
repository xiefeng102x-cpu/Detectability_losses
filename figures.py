"""Vector figures produced from full-precision paired comparisons."""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
os.chdir(Path(__file__).resolve().parent)
dst=Path('results/figures');dst.mkdir(exist_ok=True)
ink='#153249';muted='#3d5769';blue='#185a99';red='#b6461a';teal='#007560';grid='#d7e1e7'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.65,'axes.edgecolor':muted,
'text.color':ink,'axes.labelcolor':ink,'axes.labelsize':8.2,'xtick.color':muted,'ytick.color':ink,'xtick.labelsize':7.5,
'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'dejavusans','axes.spines.right':False,'axes.spines.top':False,'legend.frameon':False})
def get(key):return pd.read_csv('results/'+key+'.csv')
def init(fig,rect):
 a=fig.add_axes(rect)
 a.spines['left'].set_visible(False)
 a.tick_params(axis='y',length=0,pad=4)
 a.tick_params(axis='x',length=2.5,width=.6,pad=3)
 a.grid(axis='x',color=grid,lw=.55);a.set_axisbelow(True)
 return a
def title(f,x,tag,txt):
 f.text(x,.947,tag,weight='bold',size=11,va='center')
 f.text(x+.03,.944,txt,weight='bold',size=8.9,va='center')
def legend(a,items,x,y):
 h=[Line2D([],[],marker=mk,color=col,linestyle='None',mfc='white' if hollow else col,markeredgewidth=1,markersize=4.4,label=label) for label,col,mk,hollow in items]
 a.legend(handles=h,ncol=len(items),loc='lower center',bbox_to_anchor=(x,y),borderaxespad=0,fontsize=7.6,columnspacing=1.1,handletextpad=.35,handlelength=1.1)
def ebar(a,x,lo,hi,y,k):
 col,mk=(blue,'o') if k=='CX' else (red,'s')
 a.errorbar(x,y,xerr=[[x-lo],[hi-x]],color=col,fmt=mk,lw=1.1,ms=4.2,mew=.95,capsize=2.2,mfc=col if k=='CX' else 'white',zorder=3)
def save(f,n):
 f.savefig(dst/(n+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
 plt.close(f)
# Analytical examples in Section 2 and Supplementary Section S5.
# These curves and combinatorial counts involve no simulation.
from math import comb
f=plt.figure(figsize=(7.15,2.58))
for x,t,g in [(0.005,'a','One recorded pair'),(.349,'b','Opposite inputs'),(.692,'c','Repeated signal')]:title(f,x,t,g)
a,b,h=[f.add_axes([x,.231,.254,.515]) for x in [.057,.399,.736]]
for q,yl in zip((a,b,h),['Parity mean','Difference in means','Responsive masks']):
 q.text(0,1.09,yl,transform=q.transAxes,fontsize=8.2,color=muted)
 q.tick_params(labelsize=8,length=2.7,pad=3)
 q.grid(axis='y',color=grid,linewidth=.65,zorder=-1);q.set_axisbelow(True)
a.set(xlim=(0,np.pi),ylim=(-1.15,1.22),yticks=[-1,0,1],xlabel=r'Rotation angle $\theta$')
a.set_xticks([0,np.pi/2,np.pi],['0',r'$\pi/2$',r'$\pi$'])
x=np.linspace(0,np.pi,201)
a.plot(x,np.cos(x),lw=2,color=blue);a.plot(x,np.ones_like(x),color=red,lw=1.85,ls='--')
a.text(2.32,.65,r'$XX$',color=red,fontsize=9)
a.text(1.07,.07,r'$XI$',color=blue,fontsize=9)
x=np.linspace(-np.pi/2,np.pi/2,201)
b.set(xlim=(x[0],x[-1]),ylim=(-2.28,2.28),yticks=[-2,0,2],xlabel=r'Input angle $x_0$')
b.set_xticks([x[0],0,x[-1]],[r'$-\pi/2$','0',r'$\pi/2$'])
y=-2*np.sin(x)
b.axhline(0,lw=.65,color=muted)
b.plot(x,y,color=blue,lw=1.9)
for d in [-.65,.65]:
 v=-2*np.sin(d)
 b.plot([d,d],[0,v],lw=1,ls=':',color=blue)
 b.scatter([d],[v],s=25,facecolor='white',edgecolor=blue,linewidth=1.2,zorder=4)
b.text(.32,1.30,r'$\Delta(x_0)$',color=blue,fontsize=8.4)
counts=[comb(5,i) for i in range(6)]
assert sum(counts)==32 and sum(counts[2:])==26
h.set(xlim=(.35,6.65),ylim=(0,12.4),yticks=[0,5,10],xticks=list(range(1,7)),xlabel='Parity weight')
for j,num in enumerate(counts,1):
 h.bar(j,num,width=.69,fc=teal if j<3 else blue,zorder=3)
 h.text(j,num+.33,str(num),ha='center',fontsize=8.1)
save(f,'visibility')
pairs=[('CX',blue,'o',0),('CZ',red,'s',1)]
fig=plt.figure(figsize=(7.05,2.96))
title(fig,.005,'a','Detection in the selected basis')
title(fig,.546,'b','Gain from higher orders')
a=init(fig,[.102,.205,.395,.557]);b=init(fig,[.638,.205,.339,.557])
r=get('rates').set_index(['family','m','action'])
d=get('dual_readout').set_index(['family','case'])
c=get('contrasts').set_index(['family','m','contrast'])
keys=[(k,m) for k in ['CX','CZ'] for m in (20,30,40)]
coords=[5.4,4.4,3.4,2,1,0]
items=[('1 term',red,'s',True),('21 terms',teal,'o',False),('63 terms',blue,'D',False)]
for (k,m),y in zip(keys,coords):
 vals=[r.loc[k,m,v].power for v in ['J1','J21','J63']]
 a.plot(vals,[y]*3,lw=1.25,color='#adc3d1')
 for i,(x,(_,color,marker,hollow)) in enumerate(zip(vals,items)):
    a.plot(x,y,marker=marker,color=color,mfc='white' if hollow else color,ms=4.6,mew=1.1)
    if i!=1:a.text(x+(-1.5 if i==0 else 1.5),y,f'{x:.1f}',color=color,ha='right' if i==0 else 'left',va='center',size=7)
a.set_yticks(coords,[f'{k}   {m}' for k,m in keys],fontsize=7.7)
a.axhline(2.7,color=grid,lw=.65)
a.set(xlim=(41,104),xticks=[45,60,75,90,100],ylim=(-.55,5.95),xlabel='Detection (%)')
legend(a,items,.50,1.03)
for j,m in enumerate((20,30,40,0)):
 for k,dy in [('CX',.125),('CZ',-.125)]:
    if m:
        z=c.loc[k,m,'J63-J21'];x,l,u=z.delta,z.lo,z.hi
    else:
        z=d.loc[k,-1];x,l,u=z.delta,z.low,z.high
    ebar(b,x,l,u,3-j+dy,k)
b.axhline(.5,color=grid,lw=.65);b.set_yticks([3,2,1,0],['J   20','J   30','J   40','Dual'])
b.set(xlim=(5.45,10),ylim=(-.52,3.52),xticks=[6,7,8,9,10],xlabel='Full minus low order (percentage points)')
legend(b,pairs,.5,1.03)
save(fig,'readout')
f=plt.figure(figsize=(7.05,2.90))
title(f,.005,'a','Pilot gain by change')
title(f,.515,'b','Pilot gain by mixture')

a=init(f,[.147,.222,.312,.551]);b=init(f,[.575,.222,.397,.551])
legend(a,pairs,.48,1.035)
data=get('mixture').set_index(['family','m','case','group'])
for j in range(5):
 for k,dy in [('CX',.15),('CZ',-.15)]:
    q=data.loc[k,20,j+1,'only'];name='E63-dual'
    ebar(a,q[name],q[name+'_lo'],q[name+'_hi'],4-j+dy,k)
a.set_yticks([4,3,2,1,0],['Weak offset','Mid offset','Large offset','Two sites','One site'],fontsize=7.6)
a.set(xlim=(-23,16),xticks=[-20,-10,0,10],ylim=(-.52,4.52),xlabel='Pilot minus Dual (points)')
for ax in [a,b]:ax.grid(axis='x',color=grid,lw=.5)
a.axvline(0,color=muted,lw=.8)
b.spines['left'].set_visible(True)
b.tick_params(axis='y',length=2,width=.6,labelsize=7.5)
b.axhline(0,color=muted,lw=.8)
curves=get('curves')
for k,col,ls in [('CX',blue,'-'),('CZ',red,'--')]:
 q=curves[curves.family==k]
 x=q.weight.to_numpy()*100
 b.fill_between(x,q.lo.to_numpy(),q.hi.to_numpy(),color=col,alpha=.15,lw=0)
 b.plot(x,q.delta,color=col,lw=1.55,linestyle=ls)
 b.text(102,q.delta.to_numpy()[-1],k,color=col,size=7.5,weight='bold',ha='left',va='center')
t=get('thresholds')
t=t[(t.family=='CX') & (t.m==20) & (t.A=='E63') & (t.B=='dual')].sort_values('target')
assert len(t)==2
w,v=t.cut.to_numpy()*100
b.axhline(1,color=muted,zorder=-1,lw=.7,ls=':')
b.scatter([w,v],[0,1],marker='o',fc='white',ec=blue,s=23,zorder=5)
b.annotate(f'{w:.1f}%  (tie)',(w,0),(7.3,8.2),fontsize=7.85,ha='left',color=blue,arrowprops=dict(arrowstyle='-',lw=.8,color=blue))
b.annotate(f'{v:.1f}%  (+1 point)',(v,1),(40,-3.0),fontsize=7.85,ha='left',color=blue,arrowprops=dict(arrowstyle='-',lw=.8,color=blue))
b.set(xlim=(0,111),ylim=(-11,15),xticks=[0,20,40,60,80,100],yticks=[-10,-5,0,5,10,15],xlabel='Weak offset among changes (%)')
b.text(0,1.086,'Pilot minus Dual (percentage points)',transform=b.transAxes,fontsize=7.7,color=muted)
save(f,'mixture')

# Figure 4: Resource, noise, fault-depth and register-size boundaries
def _parse_ci(s):
 v,rest=s.split(' ',1);lo,hi=rest.strip('[]').split(', ')
 return float(v),float(lo),float(hi)

fig4,axs=plt.subplots(2,2,figsize=(7.2,5.0))
plt.subplots_adjust(left=.09,right=.97,top=.91,bottom=.10,wspace=.28,hspace=.36)
for ax,lbl in zip(axs.ravel(),('a  Preparation budget','b  Readout bit-flip noise','c  Propagated fault rank','d  Register width q')):
 ax.set_title(lbl,loc='left',fontsize=8.8,weight='bold',pad=7)
 ax.grid(axis='y',color=grid,lw=.55);ax.set_axisbelow(True)

bs=get('budget_sweep_summary')
for fam,col,mk in (('CX',blue,'o'),('CZ',red,'s')):
 s=bs[bs.family==fam]
 x=s.budget.to_numpy()/1000.0;y=s.D63_D21.to_numpy()
 axs[0,0].fill_between(x,s.lo.to_numpy(),s.hi.to_numpy(),color=col,alpha=.15,lw=0)
 axs[0,0].plot(x,y,marker=mk,color=col,lw=1.4,ms=4,label=fam)
axs[0,0].set(xlabel='Total Dual preparations (thousands)',ylabel='Gain (percentage points)')
axs[0,0].legend(fontsize=7.5)

ns=get('control_noise_summary')
for fam,col,mk in (('CX',blue,'o'),('CZ',red,'s')):
 s=ns[ns.family==fam]
 x=s.e.to_numpy(float)*100.0
 pts=[_parse_ci(v) for v in s.D63_D21]
 y=np.array([p[0] for p in pts]);lo=np.array([p[1] for p in pts]);hi=np.array([p[2] for p in pts])
 axs[0,1].fill_between(x,lo,hi,color=col,alpha=.15,lw=0)
 axs[0,1].plot(x,y,marker=mk,color=col,lw=1.4,ms=4,label=fam)
axs[0,1].set(xlabel='Readout bit-flip rate e (%)',ylabel='Gain (percentage points)')

fd=get('fault_depth_summary')
for fam,col,dx in (('CX',blue,-0.17),('CZ',red,0.17)):
 st_list=['Layer 1','Layer 2','Layer 3' if fam=='CX' else 'Layer 4','r_max >= 3']
 s=fd[fd.family==fam].set_index('stratum').loc[st_list]
 x=np.arange(len(s))+dx;y=s.D63_D21.to_numpy()
 yerr=[y-s.lo.to_numpy(),s.hi.to_numpy()-y]
 axs[1,0].bar(x,y,width=0.28,color=col,alpha=0.28,edgecolor=col,lw=0.8)
 axs[1,0].errorbar(x,y,yerr=yerr,fmt='none',ecolor=col,capsize=2.5,lw=1.2,label=fam)
axs[1,0].set(xticks=range(4),xticklabels=['Layer 1','Layer 2','Final','r >= 3'],ylabel='Higher-order gain (pp)',xlabel='Fault injection stratum')

qs=get('qubit_scaling_summary')
for fam,col,ls in (('CX',blue,'-'),('CZ',red,'--')):
 s=qs[qs.family==fam];x=s.q.to_numpy()
 axs[1,1].plot(x,s.Dall_Dw12.to_numpy(),marker='o',color=col,ls=ls,lw=1.3,ms=4,label=f'{fam} D_all')
 axs[1,1].plot(x,s.HD_Dw12.to_numpy(),marker='^',color=col,ls=':',lw=1.3,ms=4,label=f'{fam} H_D')
axs[1,1].set(xticks=[4,6,8,10],xlabel='Number of qubits q',ylabel='Gain (percentage points)')
axs[1,1].legend(fontsize=6.8,ncol=2)
save(fig4,'boundaries')
