"""Check secondary results independently with raw integers and bootstrap ranks."""
from pathlib import Path
from collections import defaultdict
import os,json,csv
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
import numpy as np
root=Path(__file__).resolve().parent
out=root/'results'
def rows(f):
    with f.open(encoding='utf8') as a:yield from csv.DictReader(a)
err=0;nt=0
def compare(a,b):
    global err,nt
    nt+=1;err=max(err,abs(float(a)-b))
    assert err<1e-8,(a,b)
rules=['first_J21','first_J63','energy_J21','energy_J63']
for j,(fam,start,n) in enumerate([('chain',281700,225),('ladder',281900,315)],1):
    H=defaultdict(lambda:np.zeros(96,int))
    for i in range(96):
        s=start+i
        z={(t['id'],t['m'],t['draw']):t for t in rows(root/f'controls/{s}.csv')}
        A=defaultdict(lambda:np.zeros((3,9),int))
        for u in rows(root/f'paths/{s}.csv'):
            t=u['id'];h=u['draw'];m=u['m']
            x=z[t,'0',h];y=z[t,m,h]
            v={k:int(int(u[k])<=50) for k in rules+['F','Q','Q120']}
            for d,name,alias in [(x,'wide','full'),(y,'wide','wide'),(x,'rand21','fixed21'),(x,'rand63','fixed63'),(y,'rand21','rand21'),(y,'rand63','rand63')]:
                v[alias]=int(int(d[name])<=50)
            alt=int(u['case'])>0
            for k,val in v.items():H[m,k,alt][i]+=val
            if alt:A[m,u['edge'],u['case']][int(u['rep'])]+=np.array([v[k] for k in ['F',*rules,'Q','wide','full']]+[1])
        for (m,_,_),a in A.items():
            assert all(a[:,-1]==3)
            for key,col in [('Q',5),('wide',6)]:
                b=a[:,col].sum()
                for u in a:
                    for label,t0 in zip([*rules,'first_all','both_all'],[*u[1:5],max(u[:3]),max(u[:5])]):
                        H[m,key,label][i]+=max(b,3*t0)-3*u[7]
    w=np.random.default_rng([181227,j]).multinomial(96,[1/96]*96,100000)
    for table in ['comparison','wide_bounds','comparator_rates']:
        for x in rows(out/(table+'.csv')):
            if x['family']!=fam:continue
            m=x['m']
            if table=='comparator_rates':
                compare(x['detection'],H[m,x['rule'],True].mean()*100/n)
                compare(x['null'],H[m,x['rule'],False].mean()*100/(n*2/9))
                continue
            if table=='comparison':
                y=H[m,x['rule'],True]-H[m,x['reference'],True]
                den=n
            else:
                y=H[m,x['broad'],x['set']];den=3*n
            compare(x['pp'],y.mean()*100/den)
            z=np.sort(w@y)*100/(96*den)
            for tag,alpha in [('lo',.025),('hi',.975),('lower12',.05/12),('upper12',1-.05/12),('lower24',.05/24),('upper24',1-.05/24)]:
                i=99999*alpha;k=int(i)
                compare(x[tag],z[k]+(z[k+1]-z[k])*(i-k))
print('Secondary numerical checks:',nt,err)
(out/'checked_controls.json').write_text(json.dumps(dict(entries=nt,max_error=err)))
