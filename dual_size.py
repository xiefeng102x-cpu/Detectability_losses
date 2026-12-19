"""Post hoc calibration check using empirical null ranks, not held-out thresholds."""
import os, numpy as np, csv
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
rows=[]
for f,s in [('CX',281700),('CZ',281900)]:
    L=[list(csv.DictReader((Path('records/dual')/(str(i)+'.csv')).open())) for i in range(s,s+96)]
    M=np.array([[[int(x[k]) for k in ('case','D21','D63')] for x in g] for g in L])
    vals=[]
    for j in [1,2]:
        null=M[:,:,j][M[:,:,0]==0];alt=M[:,:,j][M[:,:,0]!=0]
        goal=int(len(null)*.05);q=np.sort(null)[goal-1]
        gamma=(goal-(null<q).sum())/(null==q).sum()
        mod=((alt<q).mean()+gamma*(alt==q).mean())*100
        vals.append(mod)
        rows.append([f,j,(alt<=50).mean()*100,(null<=50).mean()*100,q,gamma,mod])
    print(f,len(null),len(alt),vals, vals[1]-vals[0])
with open('results/dual_empirical.csv','w',newline='') as fp:
 w=csv.writer(fp);w.writerow(['family','1_low_2_all','power','fpr','cut','probability','matched_power']);w.writerows(rows)
