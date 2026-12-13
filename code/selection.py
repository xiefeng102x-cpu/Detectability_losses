"""Independent post-decision diagnostic. No moment or case labels enter the policy."""
from concurrent.futures import ProcessPoolExecutor
from prospective import OUT,B,N0,FITS,CASES,fit_model,alternative,new_inputs,sim
from moments import means,make_map
import numpy as np
import csv,os

def run(job):
    cohort,seed=job
    stress=cohort=='stress'
    os.environ['STUDY_REPLAY']='1'
    m,theta,order=fit_model(seed,stress)
    names=m.w2_full_names
    ops=make_map(6,names)
    basis,h=sim.build_overlapping_groups(names,sim.build_overlapping_tomography_bases(6))
    hits=h*(B//15)
    z=new_inputs(np.random.default_rng([88073,seed]),2048)
    psi=z@m.build_variational_unitary(theta).T
    a=means(psi,ops)
    for ids,mat,p in sim.precompute_qwc_probs(psi[:3],basis):
        assert abs(p@mat-a[:3,ids]).max()<1e-10
    with (OUT/f'{cohort}_{seed}.csv').open() as f:
        trials=list(csv.DictReader(f))
    rows=[]
    for left in [1,3,5]:
        for case in CASES[1:]:
            v=alternative(m,theta,order,left,case,stress)
            b=means(z@v.T,ops)
            d=(b-a).mean(0)
            V=(b-a).var(0,ddof=1)
            W=np.maximum(0,2-(a*a+b*b).mean(0))
            f=V+W/hits
            g=V+W/B
            signal=d*d/f
            r=hits/B
            share=V/f
            gain=f/g
            assert abs(gain*(share+(1-share)*r)-1).max()<1e-9
            if case=='phase':
                assert max(abs(d[i]) for i,p in enumerate(names) if set(p)<=set('IZ'))<1e-11
            for t in trials:
                if t['case']!=case or int(t['edge'])!=left: continue
                k=names.index(t['label'])
                n=int(t['N'])
                direction=int(t['direction'])
                keep=signal[k]/signal.max()
                paid=n/(n+N0)*gain[k]
                ratio=keep*paid
                assert abs(ratio-n*d[k]**2/g[k]/((N0+n)*signal.max()))<1e-9
                rows.append([cohort,seed,left,case,t['rep'],n,names[k],names[signal.argmax()],d[k],
                            share[k],r[k],keep,gain[k],paid,ratio,int(direction*d[k]>0),
                            1-(share[k]+(1-share[k])*r[k])/max(keep,1e-15)])
    assert len(rows)==3*6*6*3
    print(seed,flush=True)
    return rows

if __name__=='__main__':
    jobs=[(k,i) for k in ('test','stress') for i in FITS[k]]
    with ProcessPoolExecutor(int(os.getenv('WORKERS','3'))) as pool:
        results=list(pool.map(run,jobs))
    with (OUT/'selection.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['cohort','seed','edge','case','rep','N','label','best','true_gap','input_share',
                    'hit_fraction','retention','gain','paid','ratio','correct','pilot_break_even'])
        for rows in results: w.writerows(rows)

