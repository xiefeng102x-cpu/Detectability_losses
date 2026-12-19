import os,csv,numpy as np
from pathlib import Path
import model as src
root=Path(__file__).resolve().parent
os.chdir(root)
tmp=root/'records/signals'
dest=root/'records/dual'
def summary():
    rows=[]
    for tag,start in [('CX',281700),('CZ',281900)]:
        D=np.array([[[int(row[k]) for k in ['case','D21','D63']] for row in src.load(dest/f'{s}.csv')] for s in range(start,start+96)])
        w=np.random.default_rng([20261219,start]).multinomial(96,[1/96]*96,100000)/96
        for j in [-1,0,1,2,3,4,5]:
            cond=D[:,:,0]>0 if j==-1 else D[:,:,0]==j
            z=(D[cond][:,1:]<=50).reshape(96,-1,2).mean(1)*100
            delta=z[:,1]-z[:,0]
            rows.append([tag,j,*z.mean(0),delta.mean(),*np.quantile(w@delta,[.025,.975]),int((delta>0).sum())])
    with (Path(".")/'results/dual_readout.csv').open('w',newline='') as f:
        y=csv.writer(f);y.writerow('family case D21 D63 delta low high wins'.split());y.writerows(rows)
    print("Dual paired contrasts completed")

summary()
rows=[];sig=[]
for j,(label,start) in enumerate([('CX',281700),('CZ',281900)],1):
   res=[];eff=[]
   for s in range(start,start+96):
       with np.load(tmp/f'{s}.npz') as item:res.append(item['rows']);eff.append(item['eff'])
   ef=np.vstack(eff)
   for n in sorted(set(ef[:,3])):
       sub=ef[ef[:,3]==n];lo,hi,pl,ph,il,ih=sub[:,4:].sum(0)
       sig.append([label,int(n),len(sub),lo/pl,hi/ph,hi/(hi+lo),ph/(ph+pl),ih/(il+ih),(hi/ih)/(lo/il)])
   boots=np.random.default_rng([181227,j]).multinomial(96,np.full(96,1/96),100000)/96
   for m in [20,30,40]:
       z,nul=[np.array([(c[(c[:,1]==m)&((c[:,0]==0)==q),2:]<=50).mean(0)*100 for c in res]) for q in [False,True]]
       H,U,J=z.T
       rows.append([label,m,*z.mean(0),*nul.mean(0)[:2],(H-U).mean(),*np.quantile(boots@(H-U),[.025,.975]),(J-H).mean(),*np.quantile(boots@(J-H),[.025,.975])])
for name,header,data in [('newhist','family m H U J Hfpr Ufpr H-U lo hi J-H lo2 hi2',rows),('newenergy','family n count low high signed_share pointwise_share active_weight_fraction per_mask_ratio',sig)]:
   with (root/'results'/f'{name}.csv').open('w',newline='') as f:
       wr=csv.writer(f);wr.writerow(header.split());wr.writerows(data)
   print(name,len(data))
