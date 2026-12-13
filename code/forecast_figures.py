"""Vector figures built only from the supplied trial and probability ledgers."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analysis import ROOT,TAB
import pandas as pd
from prospective import OUT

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

def make():
    reliability=pd.read_csv(TAB/'reliability.csv')
    fits=pd.read_csv(TAB/'heldout_by_fit.csv')
    f,a,b=canvas('a   Forecast for focused confirmation','b   Equal-cost detection',3.04)
    a.plot([0,1],[0,1],color=slate,ls='--',lw=.95)
    for tag,name,c,m in [('test','Internal',blue,'o'),('stress','Transfer',rust,'s')]:
        d=reliability[(reliability.N==80)&(reliability.cohort==tag)]
        a.plot(d.forecast,d.observed,color=c,marker=m,lw=1.5,ms=4.5,label=name)
    a.set(xlim=(0,1.03),ylim=(0,1.03),xlabel='Mean predicted probability',ylabel='Observed rejection fraction')
    a.legend(loc='upper left')
    for tag,metric,c,m,ls,lab in [('test','quad',blue,'o','-','Fixed, internal'),
                                  ('test','adaptive',blue,'o','--','Adaptive, internal'),
                                  ('stress','quad',rust,'s','-','Fixed, transfer'),
                                  ('stress','adaptive',rust,'s','--','Adaptive, transfer')]:
        d=fits[fits.cohort==tag].groupby('T')[metric].mean()
        b.plot(d.index/1000,d.values,marker=m,ms=5,color=c,mfc=c if ls=='-' else 'white',ls=ls,lw=1.6,label=lab)
    b.set(xticks=[48,72,120],xlim=(43,125),ylim=(.08,1.01),xlabel='Total preparations (thousands)',ylabel='Rejection fraction')
    b.legend(loc='lower right',labelspacing=.12,fontsize=7.3,ncol=2,columnspacing=.8,handlelength=2)
    save(f,'forecast')

    s=pd.read_csv(OUT/'selection.csv')
    s=s[(s.N==80)&(s.case!='omit')]
    f,a,b=canvas('a   Internal validation','b   Joint transfer shift',3.08)
    for ax,k in [(a,'test'),(b,'stress')]:
        q=s[s.cohort==k]
        cost=1/q.paid
        x=np.arange(.001,1.001,.001)
        ax.fill_between(x,x,1,color='#E7F5EE')
        ax.plot(x,x,color=ink,lw=1.0,ls='--')
        for flag,c,marker in [(1,blue,'o'),(0,rust,'x')]:
            idx=q.correct==flag
            ax.scatter(cost[idx],q.retention[idx],s=7 if flag else 11,alpha=(.26 if flag else .57),marker=marker,color=c,lw=.5)
        ax.text(.965,.11,'Below threshold',ha='right',fontsize=8,color=ink,transform=ax.transAxes)
        ax.set(xlim=(0,1.52),ylim=(-.03,1.06),xticks=[0,.3,.6,.9,1.2,1.5],xlabel='Required retention after pilot cost',ylabel='Selected signal fraction')
    save(f,'breakeven')

if __name__=='__main__':
    make()

