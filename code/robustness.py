"""Secondary comparisons. Read-only with respect to the locally frozen design and ledgers."""
from prospective import *
from forecast_report import read,criteria
from analysis import tex,TAB
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from vqc import paired
import pandas as pd

def forecast_controls():
    # Post hoc alternatives use exactly the same development fits, no parameter tuning.
    a=read('dev')
    a=a[(a.N==80)&a.case.isin(CASES[1:-1])]
    b=pd.concat([read(k) for k in ('test','stress')])
    b=b[(b.N==80)&b.case.isin(CASES[1:-1])].copy()
    rows=[]
    for name,cols in [('Peak only',['peak']),('Five summaries',FEATURES[:5]),('Nine features',[f for f in FEATURES if f not in ('share','pred_gain')])]:
        x=a[cols].to_numpy()
        t=b[cols].to_numpy()
        std=x.std(0); std[std<1e-9]=1.
        model=LogisticRegression(C=1.,max_iter=2000,solver='lbfgs',tol=1e-9)
        model.fit((x-x.mean(0))/std,a.focus)
        pr=model.predict_proba((t-x.mean(0))/std)[:,1]
        loss=(pr-b.focus)**2
        b[name]=loss
        for k in ('test','stress'):
            idx=b.cohort==k
            d=(loss[idx]-b.brier[idx]).groupby(b.seed[idx]).mean()
            avg,lo,hi=criteria(d,.95)
            print(k,name,'Brier',loss[idx].mean(),'difference',avg,lo,hi)
            rows.append([name,('Internal' if k=='test' else 'Transfer'),f'{loss[idx].mean():.4f}',
                         f'\\({avg:+.4f}\\)',f'\\([{lo:+.4f},{hi:+.4f}]\\)'])
    tex('ablation',rows)
    b.groupby(['cohort','seed'])[['Peak only','Five summaries','Nine features','brier']].mean().to_csv(TAB/'forecast_controls.csv')

def circuits():
    # Independent gate construction using Qiskit, including closing-edge CX and reverse order.
    os.environ['STUDY_REPLAY']='1'
    maximum=0
    count=0
    for kind,seed in [('dev',12000),('test',13000),('stress',14000)]:
        stress=kind=='stress'
        model,theta,order=fit_model(seed,stress)
        x=np.random.default_rng([seed,1953]).normal(size=6)
        vec=model.encode_batch(x[None,:])[0]
        for edge in range(6):
            for case in CASES:
                qc=QuantumCircuit(6)
                for j,angle in enumerate(x): qc.ry(angle,j)
                for layer,t in enumerate(theta.reshape(-1,6,2)):
                    final=(layer==model.n_layers-1)
                    for j,(a,b) in enumerate(t):
                        if final and j==edge and case=='angle': a+=.3 if stress else .2
                        qc.ry(a,j)
                        qc.rz(b,j)
                    for j in order:
                        target=(j+1)%6
                        if final and j==edge and case in ('weak','middle','strong','omit'):
                            if case!='omit':
                                delta=dict(weak=.2,middle=.5,strong=.8)[case]+(.1 if stress else 0.)
                                qc.h(target);qc.cp(np.pi+delta,j,target);qc.h(target)
                        else:
                            qc.cx(j,target)
                if case=='phase': qc.rzz(.55 if stress else .4,edge,(edge+1)%6)
                test=sim.qiskit_state_to_big_endian(Statevector.from_instruction(qc).data,6)
                orig=alternative(model,theta,order,edge,case,stress)@vec
                maximum=max(maximum,float(abs(orig-test).max()))
                count+=1
    print('State comparisons',count,'largest amplitude discrepancy',maximum)
    assert count==126 and maximum<1e-10

def test_statistics():
    rng=np.random.default_rng(17190)
    for n in SIZES:
        d=rng.normal(size=(n,153))
        signs=rng.choice([-1.,1.],size=(251,n))
        signs[0]=1
        exact=[]
        for row in signs:
            signed=row[:,None]*d
            exact.append((abs(signed.mean(0))/np.sqrt(signed.var(0,ddof=1)/n+EPS)).max())
        assert pval(np.array(exact))==paired_stats(d,signs)
    print('Randomization ordering verified against direct t-statistics')

if __name__=='__main__':
    forecast_controls()
    circuits()
    test_statistics()

