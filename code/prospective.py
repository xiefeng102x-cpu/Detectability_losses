"""A charged pilot and fresh confirmation. See PLAN.md before running."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,csv,sys,os,time
import numpy as np
from scipy.special import ndtr,expit
from sklearn.linear_model import LogisticRegression
import sim
from vqc import sample

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'study'
FITS={'dev':range(12000,12016),'test':range(13000,13020),'stress':range(14000,14020)}
CASES=['clean','weak','middle','strong','phase','angle','omit']
FIXED=['full','compact','zonly','quad']
SPLIT=['focus','broad','thin']
FEATURES=['peak','runner','fifth','top10','rms','share','hits','single','zpeak','pred_gain','logdiff']
N0=40
B=300
SIZES=(40,80,160)
M=N0+max(SIZES)
EPS=1.e-6
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fit_model(seed,stress):
    m=sim.QuantumSystem(6,4 if stress else 3)
    order=list(range(6))
    if stress:
        order.reverse()
        m.ring_cnots=m.ring_cnots[::-1]
        m.entangler=np.eye(64)
        for g in m.ring_cnots: m.entangler=g@m.entangler
        m.entangler_perm=np.argmax(abs(m.entangler),axis=0)
        m.entangler_inv_perm=np.argsort(m.entangler_perm)
    rng=np.random.default_rng([60413,seed])
    x,y=m.generate_dataset(rng,60)
    path=OUT/f'angles_{seed}.json'
    if os.environ.get('STUDY_REPLAY')=='1':
        theta=np.array(json.loads(path.read_text()))
    else:
        theta=m.train_vqc(x,y,rng)
        path.write_text(json.dumps(theta.tolist()))
    return m,theta,order

def alternative(m,theta,order,left,case,stress):
    u=m.build_variational_unitary(theta)
    right=(left+1)%6
    if case=='clean': return u
    if case=='phase':
        return sim.build_rzz_matrix(6,left,right,.55 if stress else .4)@u
    if case=='angle':
        p=theta.copy().reshape(-1,6,2)
        p[-1,left,0]+=.3 if stress else .2
        return m.build_variational_unitary(p.ravel())
    delta={'weak':.2,'middle':.5,'strong':.8,'omit':0.}[case]+.1*int(stress)
    idx=order.index(left)
    g=np.eye(64) if case=='omit' else sim.build_approx_cnot_matrix(6,left,right,delta)
    assert np.allclose(sim.build_cnot_matrix(6,left,right),m.ring_cnots[idx])
    tail=np.eye(64)
    for c in m.ring_cnots[idx+1:]: tail=c@tail
    return tail@g@m.ring_cnots[idx].conj().T@tail.conj().T@u

def pval(values):
    return (1+int(np.sum(values[1:]>=values[0]-1e-12)))/251

def paired_stats(d,signs,quad=False):
    # Invariant denominators give the same ordering as max-t with epsilon.
    n=len(d)
    second=np.sum(d*d,axis=0)
    raw=signs@d
    z=raw*raw/(second+n*(n-1)*EPS)
    p=pval(z.max(1))
    return (p,pval(z.sum(1))) if quad else p

def screen(a,b,hits,hasz):
    d=b-a
    avg=d.mean(0)
    var=d.var(0,ddof=1)
    t=np.abs(avg)/np.sqrt(var/N0+EPS)
    k=int(np.argmax(t))
    s=1 if avg[k]>=0 else -1
    # Unbiased conditional shot variance estimate prior to truncating V.
    w=(2-a[:,k]**2-b[:,k]**2).mean()*hits[k]/(hits[k]-1)
    v=max(0.,var[k]-w/hits[k])
    peak=np.sort(t)[::-1]
    gain=np.sqrt((v+w/hits[k]+EPS)/(v+w/B+EPS))
    feat=[peak[0],peak[1],peak[4],peak[:10].mean(),np.sqrt((t*t).mean()),
          v/(v+w/hits[k]+EPS),hits[k],int(k<18),t[hasz].max(),gain,np.log(abs(avg[k])+1e-6)]
    return k,s,abs(avg[k]),v,w,np.array(feat)

def new_inputs(rng,n):
    x=rng.normal(rng.choice([-.65,.65],size=(n,1)),.35,size=(n,6))
    z=np.ones((n,1))
    for xi in x.T:
        z=(z[:,:,None]*np.column_stack((np.cos(xi/2),np.sin(xi/2)))[:,None,:]).reshape(n,-1)
    return z

def assess(state,groups,hits,hasz,log_key,names,lock):
    fg,cg,zg=groups
    def stream(k):
        return np.random.default_rng([70316]+log_key+[k])
    # Pilot is generated before any subsequent measurements.
    pilot_state=np.vstack([state[:N0],state[M:M+N0]])
    confirm_state=np.vstack([state[N0:M],state[M+N0:]])
    p0,p1=np.split(sample(pilot_state,fg,len(names),B,stream(1))[0],2)
    k,sgn,d,v,w,feat=screen(p0,p1,hits,hasz)
    # No data from the confirmation batch enter these decisions.
    choices={n:predict(lock,n,feat) for n in SIZES} if lock else None
    basis=next(g for g in fg if k in g[1])
    ids,matrix,probs=sim.precompute_qwc_probs(confirm_state,[basis])[0]
    mu=probs@matrix[:,ids.index(k)]
    plus=stream(2).binomial(B,np.clip((1+mu)*.5,0,1))
    u1,u2=np.split(plus,2)
    focus=sgn*(u2-u1)*2/B
    p0c,p1c=np.split(sample(confirm_state,fg,len(names),B,stream(3))[0],2)
    broad=p1c-p0c
    full=np.vstack([p1-p0,broad])
    x,y=np.split(sample(state,cg,len(names),B,stream(4))[0],2)
    compact=y-x
    ids,mat,pr=sim.precompute_qwc_probs(state,zg)[0]
    x,y=np.split((stream(5).multinomial(B,pr)@mat)/B,2)
    zonly=y-x
    rows=[]
    for n in SIZES:
        size=n+N0
        signs=stream(100+n).choice([-1.,1.],size=(251,size))
        signs[0]=1
        flips=signs[:,N0:]
        pf,pq=paired_stats(full[:size],signs,True)
        tests=[pf,paired_stats(compact[:size],signs),paired_stats(zonly[:size],signs),pq,
               pval(flips@focus[:n]),paired_stats(broad[:n],flips),pval(flips@(sgn*broad[:n,k]))]
        plug=ndtr(d*np.sqrt(n/(v+w/B+EPS))-1.6448536269514722)
        vals=[2*size*B,n,names[k],sgn,d,v,w,plug]+feat.tolist()+tests
        if lock:
            pred,action=choices[n]
            vals+=pred+[action,tests[4+SPLIT.index(action)]]
        rows.append(vals)
    return rows

def run(job):
    cohort,seed=job
    start=time.perf_counter()
    lock=None if cohort=='dev' else json.loads((OUT/'frozen.json').read_text())
    stress=cohort=='stress'
    m,theta,order=fit_model(seed,stress)
    u=m.build_variational_unitary(theta)
    names=m.w2_full_names
    hasz=np.array([set(p)<=set('IZ') for p in names])
    fg,h=sim.build_overlapping_groups(names,sim.build_overlapping_tomography_bases(6))
    cg,_=sim.build_overlapping_groups(names,json.loads((ROOT/'data'/'covers.json').read_text())['6'])
    zg,_=sim.build_overlapping_groups([p for p,b in zip(names,hasz) if b],['Z'*6])
    assert len(cg)==12 and len(fg)==15 and sum(hasz)==21 and B%12==B%15==0
    hits=h*(B//len(fg))
    cols=['cohort','seed','edge','case','rep','T','N','label','direction','d','V','W','naive']+FEATURES+FIXED+SPLIT
    if lock: cols+=['pr_'+s for s in SPLIT]+['action','adaptive']
    with (OUT/f'{cohort}_{seed}.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(cols)
        for left in ([0,2,4] if cohort=='dev' else [1,3,5]):
            for i,case in enumerate(CASES):
                v=alternative(m,theta,order,left,case,stress)
                assert np.allclose(v.conj().T@v,np.eye(64),atol=1e-10)
                for rep in range(6):
                    key=[seed,left,i,rep]
                    z=new_inputs(np.random.default_rng([70316]+key+[0]),M)
                    state=np.vstack([z@u.T,z@v.T])
                    for row in assess(state,(fg,cg,zg),hits,hasz,key,names,lock):
                        assert len(row)+5==len(cols)
                        writer.writerow([cohort,seed,left,case,rep]+row)
    print(cohort,seed,round(time.perf_counter()-start,2),flush=True)

def fit_lock():
    import pandas as pd
    frames=[pd.read_csv(OUT/f'dev_{i}.csv') for i in FITS['dev']]
    a=pd.concat(frames,ignore_index=True)
    x=a[a.case.isin(CASES[1:-1])]
    assert len(x)==16*3*5*6*3
    rates=(x[FIXED]<=.05).mean()
    lock={'winner':rates.idxmax(),'dev':rates.to_dict(),'models':{},
          'plan':sha(ROOT/'PLAN.md'),'source':sha(Path(__file__)),
          'training':{str(i):sha(OUT/f'dev_{i}.csv') for i in FITS['dev']}}
    for n in SIZES:
        y=x[x.N==n]
        features=y[FEATURES].to_numpy(float)
        center=features.mean(0)
        scale=features.std(0)
        scale[scale<1e-9]=1.
        params={'center':center.tolist(),'scale':scale.tolist()}
        for s in SPLIT:
            target=(y[s]<=.05).astype(int)
            model=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,tol=1e-9)
            model.fit((features-center)/scale,target)
            params[s]=[float(target.mean()),float(model.intercept_[0]),model.coef_[0].tolist()]
        lock['models'][str(n)]=params
    (OUT/'frozen.json').write_text(json.dumps(lock,indent=2))
    print('Development rates',rates.to_dict(),lock['winner'],sha(OUT/'frozen.json'))

def predict(lock,n,feat):
    model=lock['models'][str(n)]
    x=(feat-np.array(model['center']))/np.array(model['scale'])
    pred=[float(expit(model[s][1]+np.dot(model[s][2],x))) for s in SPLIT]
    return pred,('focus' if pred[0]>=pred[1] else 'broad')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['dev','freeze','validate'])
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    if stage=='freeze':
        fit_lock()
    else:
        if stage=='validate':
            lock=json.loads((OUT/'frozen.json').read_text())
            assert sha(ROOT/'PLAN.md')==lock['plan'] and sha(Path(__file__))==lock['source']
            assert all(sha(OUT/f'dev_{i}.csv')==v for i,v in lock['training'].items())
        jobs=[(k,i) for k,grp in FITS.items() if (k=='dev')==(stage=='dev') for i in grp]
        with ProcessPoolExecutor(int(os.getenv('WORKERS','4'))) as pool:
            list(pool.map(run,jobs))

