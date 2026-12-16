"""Print-ready vector panels generated only from reported fit-cluster results."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parent
O=root/'results'
x=pd.read_csv(O/'intervals.csv').set_index(['family','name','metric'])
b=pd.read_csv(O/'actions.csv').set_index(['family','policy'])
navy='#153850';teal='#00746f';orange='#b64d15';grid='#d7e2e4'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'axes.edgecolor':grid,'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'svg.fonttype':'none','pdf.fonttype':42})
f,axes=plt.subplots(1,3,figsize=(8.7,3.52))
f.subplots_adjust(left=.119,right=.976,bottom=.21,top=.735,wspace=.79)
levels=[['Peak only','With graph','Within cell'],['Low risk','High risk'],['Focus','Switch','Q80','Soft','Q120']]
for i,ax in enumerate(axes):
    l=levels[i]
    ax.set_yticks(range(len(l)),l)
    ax.set_ylim(len(l)-.5,-.5)
    ax.tick_params(axis='both',length=0,pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis='x',linewidth=.65,color=grid)
    ax.set_title(['a   Risk ranking','b   Q80 minus focus','c   Detection rate'][i],loc='left',pad=14,fontweight='bold',fontsize=9.1)
    for k,(family,color,marker) in enumerate([('chain',teal,'o'),('ladder',orange,'s')]):
        if i==0:v=[x.loc[family,sc,metric][['value','lo95','hi95']].to_numpy() for sc,metric in [('weak','AUC'),('blind','AUC'),('blind','matched_auc')]]
        if i==1:v=[100*x.loc[family,'blind',met][['value','lo95','hi95']].to_numpy() for met in ['low_Q80','high_Q80']]
        if i==2:v=[100*b.loc[family,met][['rate','lower','upper']].to_numpy() for met in ['F','blind_Q80','Q80','soft','Q120']]
        y=np.arange(len(l))+(2*k-1)*.137
        p,a,c=np.array(v).T
        ax.errorbar(p,y,xerr=[p-a,c-p],fmt=marker,ms=5,color=color,capsize=2.3,lw=1.3)
    if i==0:ax.set(xlim=(.49,.905),xticks=[.5,.7,.9],xlabel='AUROC')
    if i==1:
        ax.set(xlim=(-3,24),xticks=[0,10,20],xlabel='Percentage points')
        ax.axvline(0,color=navy,ls='--',lw=.8)
    if i==2:ax.set(xlim=(63,90),xticks=[65,75,85],xlabel='Detection rate (%)')
f.legend([Line2D([],[],color=teal,marker='o',lw=0),Line2D([],[],color=orange,marker='s',lw=0)],['CX chain  ·  40 trained circuits','CZ ladder  ·  32 random circuits'],ncol=2,loc='upper center',frameon=False,bbox_to_anchor=(.52,1.005))
for ext in ['svg','pdf','png']:
 f.savefig(root/'figures'/('risk_and_detection.'+ext),bbox_inches='tight',pad_inches=.09,dpi=200)
