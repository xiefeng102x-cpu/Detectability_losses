"""Post hoc diagnostic only, never pooled. Stress-test the anomalous 172 pilots
with a completely invariant first basis on chains at m=40. Each pilot supplies
100 new independent 80-input continuations. Direct unconditional histograms."""
from audit_states import R,D,read,protocol,qmat,mixing,matrix,small,NAMES,sub
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import json,csv,os
dest=R/'article'
def run(s):
    t=json.loads((D/'parameters'/f'{s}.json').read_bytes())
    mask={x['id'] for x in read(R/'matched'/f'{s}.csv') if x['m']=='40' and x['basis_blind']=='1'}
    U=qmat('chain',t,0,0)
    data=[]
    for x in read(R/'paths'/f'{s}.csv'):
        if x['id'] not in mask or x['case']=='0' or x['draw']!='0' or x['m']!='40':continue
        i,c,j,b,k=map(int,[x['edge'],x['case'],x['rep'],x['first'],x['k']])
        V=qmat('chain',t,i,c)
        M=mixing(b)
        A=M@U;B=M@V
        off=B@A.conj().T
        assert abs(off-np.diag(np.diag(off))).max()<1.e-10
        col=sub.index(tuple(j for j,a in enumerate(NAMES[k]) if a!='I'))
        key=[190621,s,i,c,j]
        for h in range(100):
            g=np.random.default_rng([*key,h])
            psi=protocol.new_inputs(g,80)
            p0,p1=[np.abs(psi@G.T)**2 for G in (A,B)]
            assert abs(p0-p1).max()<1.e-11
            a,bv=[g.multinomial(300,pp/pp.sum(1,keepdims=True)) for pp in (p0,p1)]
            d=(bv-a)@matrix/300
            sig=g.choice([-1.,1.],(1000,80));sig[0]=1.
            vals=(sig@d)**2/((d*d).sum(0)+80*79*1e-6)
            rank=lambda v:1+sum(v[1:]>=v[0]-1e-12)
            data.append((s,x['id'],h,rank(vals[:,col]),rank(vals[:,small].sum(1)),rank(vals.sum(1))))
    return data
if __name__=='__main__':
    from itertools import chain
    with ProcessPoolExecutor(4) as pool:
        rows=list(chain.from_iterable(pool.map(run,range(281700,281796))))
    assert len(rows)==17200 and len({row[1] for row in rows})==172
    with (dest/'diagnostic.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['seed','id','repeat','J1','J21','J63']);w.writerows(rows)
    v=np.array([x[3:] for x in rows])<=50
    print(v.sum(0),v.mean(0),v[:,2].mean()-v[:,0].mean())
