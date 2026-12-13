"""Vector figures built only from the supplied trial and probability ledgers."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analysis import ROOT,loadall

F=ROOT/'figures'
F.mkdir(exist_ok=True)
blue='#155C91'; ink='#142F49'; teal='#08786E'; rust='#B94F25'; slate='#667985'
mpl.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#95A2AB','text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold',
                     'axes.titlesize':10,'legend.frameon':False,'legend.fontsize':8,
                     'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.labelsize':9})
def canvas(title1,title2,h=2.85,w=7.1,ratios=(1,1)):
    f,(a,b)=plt.subplots(1,2,figsize=(w,h),width_ratios=ratios)
    for ax,s in zip([a,b],[title1,title2]):
        ax.set_title(s,loc='left',pad=10)
        ax.tick_params(length=2.5)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.55,color='#DDE4E7')
    return f,a,b

def save(f,name):
    f.tight_layout(pad=.35,w_pad=1.75)
    f.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.045,metadata={'CreationDate':None})
    plt.close(f)
v,z,r,m,df=loadall()
f,a,b=canvas('a   Linear contrast retained in Z','b   Same Z counts, different tests',3.00)
q=df.sort_values('r1')
x=np.arange(1,13)
a.vlines(x,q.r1,q.r2,color='#ADB8C0',lw=1.6)
a.scatter(x,q.r1,color=blue,label='Singles',s=22)
a.scatter(x,q.r2,color=teal,label='Singles + pairs',s=21,marker='s')
a.set(ylim=(-.04,1.06),xticks=[1,3,5,7,9,12],xlabel='Circuit rank by single-site fraction',ylabel=r'$J_f\,/\,J$')
a.legend(loc='center left',facecolor='white',frameon=True,framealpha=.97,edgecolor='none')
zz=z.drop(columns=['rep','seed']).groupby(['case','B']).mean()
labels=['Singles','+ pairs','Histogram','Energy','9 bases']
ix=np.arange(5)
for k,offset,c,la in [('compile',-.18,blue,'Compilation'),('phase',.18,rust,'Phase')]:
    b.bar(ix+offset,zz.loc[k,50][['single','parity','hist','energy','oa']],width=.345,color=c,label=la)
b.axvline(2.5,color=slate,linestyle=':',lw=1.0)
b.axhline(.05,ls='--',color=ink,lw=.7)
b.set_xticks(ix,labels,rotation=22,ha='right')
b.set(ylim=(0,1.17),ylabel='Rejection rate at 8,000 preparations',yticks=np.arange(0,1.01,.25))
b.legend(loc='upper center',ncol=2,columnspacing=.9,handlelength=1.25,borderaxespad=.15)
save(f,'contrast')

f,a,b=canvas('a   Reuse of compatible measurements','b   Input allocation at fixed total cost',2.92)
g=v[v.N==80].groupby(['n','seed','method']).alt.mean().unstack()
for i,n in enumerate([6,8]):
    w=g.loc[n]
    xx=np.array([i*2.6,i*2.6+1])
    for j,u in enumerate(w[['assigned','reuse']].to_numpy()):
        a.plot(xx,u,marker='o',ms=3,color=slate,alpha=.43,lw=.86)
    a.plot(xx,w[['assigned','reuse']].mean(),color=blue,lw=2.25,marker='D',ms=5)
    a.text(xx.mean(),1.044,f'{n} qubits',ha='center',weight='bold',fontsize=8.5)
a.set(xticks=[0,1,2.6,3.6],xticklabels=['Assigned','Reuse','Assigned','Reuse'],xlim=(-.42,4.02),ylim=(-.04,1.15),ylabel='Rejection rate under deviation')
a.tick_params(axis='x',labelsize=8)
w=v[v.n==8].groupby(['method','N','seed']).alt.mean()
for k,c,marker,l in [('fixed',blue,'o','Independent'),('paired',teal,'s','Paired')]:
    u=w.loc[k].unstack()
    b.errorbar([0,1,2],u.mean(axis=1),yerr=2.201*u.std(axis=1)/np.sqrt(12),lw=1.85,marker=marker,ms=5,
               color=c,label=l,capsize=3.5)
b.set(xticks=[0,1,2],xticklabels=['20 × 4,000','40 × 2,000','80 × 1,000'],xlim=(-.22,2.22),ylim=(0,1.06),xlabel='Rows × shots per arm (8 qubits)',ylabel='Rejection rate under deviation')
b.legend(loc='lower right',ncol=1)
save(f,'allocation')

f,a,b=canvas('a   No circuit change','b   Approximate compilation',2.85)
gr=r[r.p==.02].groupby(['mode','B'])[['null','alt']].mean()
for i,ax in enumerate([a,b]):
    for k,c,marker,ls,label in [('raw',rust,'o','-','Raw'),('known',slate,'x','--','Known rates'),
                                 ('bias','#7E5095','^',':','Biased calibration'),('cross',teal,'s','-','Cross-calibrated')]:
        ax.plot([0,1,2],gr.loc[k].iloc[:,i],color=c,ls=ls,marker=marker,ms=5,lw=1.6,label=label)
    ax.set(xticks=[0,1,2],xticklabels=['8,000','32,000','160,000'],xlabel='Total preparations',xlim=(-.12,2.1),ylabel='Rejection rate')
a.set(ylim=(-.015,1.06),yticks=[0,.25,.5,.75,1])
a.axhline(.05,color=ink,ls='--',lw=.75)
b.set(ylim=(.775,1.025),yticks=[.8,.85,.9,.95,1.])
b.legend(loc='lower right',fontsize=8.1,handlelength=1.7,labelspacing=.32)
save(f,'matching')

