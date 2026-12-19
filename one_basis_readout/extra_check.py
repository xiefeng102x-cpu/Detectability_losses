"""Post hoc sensitivity checks on challenge endpoints. No simulator or study analysis imports."""
import numpy as np,csv,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
s=Path("work/Analysis/study")
def read(p):
 with p.open() as f:yield from csv.DictReader(f)
def save(p,items):
 with open('checks/'+p+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def ri(row,*keys):return [int(row[k]) for k in keys]
unif=[];results=[];tot=0
for f,start,edges in [('CX',281700,5),('CZ',281900,7)]:
 nr=45*edges;nz=10*edges
 Y=[];B=[];F=[]
 for seed in range(start,start+96):
    name=str(seed)+'.csv'
    orig={(x['id'],x['draw']):ri(x,'rand63') for x in read(s/'controls'/name) if x['m']=='0'}
    data={(x['id'],x['draw']):ri(x,'Z','X2','dual','hist','R0check') for x in read(Path('work/new')/name)}
    assert all(orig[k]==[v[-1]] for k,v in data.items()) and len(orig)==len(data)==nr+nz
    tot+=len(orig)
    y={};null={}
    for a in read(s/'paths'/name):
        k=(a['id'],a['draw'])
        store=y if int(a['case']) else null
        if k not in store:store[k]=data[k]+[0]*6
        idx=5+2*(int(a['m'])//10-2)
        store[k][idx:idx+2]=ri(a,'first_J63','energy_J63')
    assert len(y)==nr and len(null)==nz
    Y.append(list(y.values()));F.append(list(null.values()))
 Y=np.array(Y);F=np.array(F)
 assert Y.min()>0 and F.min()>0
 names=['Z','X2','dual','hist','R0','J20','E20','J30','E30','J40','E40']
 fixed=(Y<=50).mean(1)*100
 weights=np.random.default_rng([9312,start]).multinomial(96,[1/96]*96,100000)/96
 for j,i in [(j,i) for j in range(5,11) for i in range(4)]+[(3,4)]:
    ranks=fixed[:,j]-fixed[:,i];q=weights@ranks
    l,u=np.quantile(q,[.025,.975]);la,ua=np.quantile(q,[.025/48,1-.025/48])
    results.append(dict(family=f,action=names[j],benchmark=names[i],diff=ranks.mean(),low=l,high=u,post_lo48=la if j!=3 else '',post_hi48=ua if j!=3 else ''))
 for i,n in enumerate(names):
    a=np.sort(F[:,:,i].ravel());k=int(.05*len(a));t=a[k-1]
    p=(k-(a<t).sum())/(a==t).sum()
    sens=((Y[:,:,i]<t).mean()+p*(Y[:,:,i]==t).mean())*100
    unif.append(dict(family=f,route=n,rate=fixed[:,i].mean(),fpr=(a<=50).mean()*100,cut=t,gamma=p,adjusted=sens))
save("posthoc",results);save("equal_size",unif)
print('R0 ranks',tot)
for k in results:
 if (k['family']=='CZ' and k['benchmark']=='Z') or (k['family']=='CX' and k['benchmark']=='X2') or k['action']=='hist':
    print(k['family'],k['action'],k['benchmark'],*[round(v,3) if v!='' else '' for v in list(k.values())[3:]])
print('All practical 1 pp decisions from initial signed lower limits')
targets=[x for x in read('checks/contrasts.csv'.replace('checks/', 'checks/')) if x['contrast'].split('-')[-1] in ['Z','X2','dual','hist']]
assert len(targets)==48
print(max(float(x['lower48']) for x in targets if x['contrast'].endswith('-dual')))
