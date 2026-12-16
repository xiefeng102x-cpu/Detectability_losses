"""Post hoc null-only replication: 200 extra repetitions per fixed circuit. No threshold changes."""
from run import *
from analysis import Clusters,summary,fields
import pandas as pd
def trial(job):
    fam,seed=job
    _,_,u=setup(fam,seed,usejson(R/f'parameters/{seed}.json'))
    lock=usejson(R/'locked.json');rows=[]
    for i in range(200):
        def fresh(j):return np.random.default_rng([62117,seed,i,j])
        def measure(n,j):
            psi=protocol.new_inputs(fresh(j),n)@u.T
            return np.split(sample(np.vstack((psi,psi)),FG,153,300,fresh(j+1))[0],2)
        a,b=measure(40,1)
        k,s,x=blind.features(a,b,HITS,NAMES,ref(fam))
        high=x['blind']>=lock['cut']['blind']
        state=protocol.new_inputs(fresh(3),80)@u.T
        basis=next(g for g in FG if k in g[1])
        cols,mat,p=sim.precompute_qwc_probs(state,[basis])[0]
        mu=p@mat[:,cols.index(k)]
        v=fresh(4).binomial(300,np.clip((1+mu)/2,0,1),size=(2,80))
        focus=s*(v[1]-v[0])*2/300
        aa,bb=np.split(sample(np.vstack([state,state]),FG,153,300,fresh(5))[0],2)
        sgn=fresh(6).choice([-1.,1.],size=(1000,120));sgn[0]=1
        z=paired(bb-aa,sgn[:,40:])
        weights=(b-a).mean(0)**2/((b-a).var(0,ddof=1)/40+1e-6)
        ff=count(sgn[:,40:]@focus);qq=count(z.sum(1))
        rows.append(dict(family=fam,seed=seed,rep=i,high=int(high),F=ff,Q80=qq,policy=qq if high else ff,soft=count(z@(weights/(weights.sum()+1e-12))),Q120=count(paired(np.vstack([b-a,bb-aa]),sgn).sum(1))))
    print(seed,len(rows),flush=True)
    return rows
if __name__=='__main__':
    check();assert inputs()==usejson(R/'commit.json')
    with cf.ProcessPoolExecutor(6) as pool:rows=[line for batch in pool.map(trial,JOBS) for line in batch]
    assert len(rows)==14400
    writecsv(R/'results/extra_null_trials.csv',rows)
    result=[]
    for fam,x in pd.DataFrame(rows).groupby('family'):
        b=Clusters(x)
        for var in ['F','Q80','policy','soft','Q120']:
            val=x[var]<=50
            for tag,m in [('all',x.high>=0),('high',x.high==1),('low',x.high==0)]:
                result.append([fam,var,tag,int(m.sum()),int((val&m).sum()),*summary(b.rate(val,m))[:3]])
    df=pd.DataFrame(result,columns='family method group n rejects rate lo95 hi95'.split())
    df.to_csv(R/'results/extra_null.csv',index=False)
    print(df[df.group=='all'].to_string(index=False))
