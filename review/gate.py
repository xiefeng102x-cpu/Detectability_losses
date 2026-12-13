"""Additional referee controls. Execute from the revision root."""
from pathlib import Path
import os,sys,json,csv
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",STUDY_REPLAY="1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import binomtest,t
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import prospective as p
OUT=ROOT/'review'
def tests(d,g):
    n=len(d)
    v=(g@d)**2/((d*d).sum(axis=0)+n*(n-1)*1e-6)
    def val(a): return (1+(a[1:]>=a[0]-1e-12).sum())/251
    return val(v.max(1)),val(v.sum(1))
def run(job):
    k,i=job
    m,theta,order=p.fit_model(i,k=='stress')
    u=m.build_variational_unitary(theta)
    names=m.w2_full_names
    f,h=p.sim.build_overlapping_groups(names,p.sim.build_overlapping_tomography_bases(6))
    zn=[x for x in names if set(x)<=set('IZ')]
    z=p.sim.build_overlapping_groups(zn,['ZZZZZZ'])[0]
    assert zn[0]=='ZIIIII'
    ref=pd.read_csv(p.OUT/f'{k}_{i}.csv',float_precision='round_trip')
    ref=ref[ref.N==80].set_index(['edge','case','rep'])
    out=[]
    for l in [1,3,5]:
        for c,case in enumerate(p.CASES):
            v=p.alternative(m,theta,order,l,case,k=='stress')
            for rep in range(6):
                def stream(n): return np.random.default_rng([70316,i,l,c,rep,n])
                r=ref.loc[l,case,rep]
                a=p.new_inputs(stream(0),200)
                states=np.vstack([a@u.T,a@v.T])
                g=stream(180).choice([-1.,1.],size=(251,120));g[0]=1
                ids,mat,prob=p.sim.precompute_qwc_probs(states,z)[0]
                h0,h1=np.split(stream(5).multinomial(300,prob)/300,2)
                h0,h1=h0[:120],h1[:120]
                b0,b1=h0@mat,h1@mat
                zmax,zquad=tests(b1-b0,g)
                z0=tests(b1[:,:1]-b0[:,:1],g)[0]
                cls=tests(((h1[:,:32].sum(1)>.5+1e-12).astype(int)-(h0[:,:32].sum(1)>.5+1e-12).astype(int))[:,None],g)[0]
                hm,hq=tests(h1-h0,g)
                y0,y1=np.split(p.sample(np.vstack([states[40:200],states[240:]]),f,len(names),300,stream(3))[0],2)
                bm,bc=tests(y1[:80]-y0[:80],g[:,40:])
                x0,x1=np.split(p.sample(np.vstack([states[:40],states[200:240]]),f,len(names),300,stream(1))[0],2)
                fm,fq=tests(np.vstack([x1-x0,y1[:80]-y0[:80]]),g)
                assert abs(np.array([r.zonly,r.full,r.quad,r.broad])-[zmax,fm,fq,bm]).max()<1e-10
                out.append([k,i,l,case,rep,z0,cls,zmax,zquad,hm,hq,fq,bc,bm,r.focus,r.adaptive])
    print(k,i,flush=True)
    return out
def report():
    a=pd.read_csv(OUT/'gate_trials.csv')
    cols=list(a.columns[5:])
    a[cols]=(a[cols]<=.05).astype(int)
    a['category']=np.select([a.case=='clean',a.case=='omit'],['null','omit'],'main')
    b=a.groupby(['cohort','category'])[cols].mean()
    b.to_csv(OUT/'gate_rates.csv')
    a.groupby(['cohort','case'])[cols].mean().to_csv(OUT/'gate_cases.csv')
    print(b.round(4).to_string())
    rows=[]
    for k in ['test','stress']:
        m=a[(a.cohort==k)&(a.category=='main')].groupby('seed')[cols].mean()
        for l,r in [('Q',x) for x in cols[:6]]+[('Q','Q80'),('Q80','adaptive'),('adaptive','focus'),('adaptive','broad')]:
            d=m[l]-m[r]
            q=d.sem()*t.ppf(.975,19)
            rows.append([k,l,r,d.mean(),d.mean()-q,d.mean()+q,(d>0).sum(),(d<0).sum(),binomtest(int((d>0).sum()),int((d!=0).sum())).pvalue])
    pd.DataFrame(rows,columns=['cohort','first','second','mean','low','high','positive','negative','sign_p']).to_csv(OUT/'gate_contrasts.csv',index=False)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        runs=list(pool.map(run,[(k,i) for k in ['test','stress'] for i in p.FITS[k]]))
    with (OUT/'gate_trials.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['cohort','seed','edge','case','rep','Z0','label','Zmax','Zquad','HistMax','HistQuad','Q','Q80','broad','focus','adaptive'])
        for rows in runs:w.writerows(rows)
    report()
