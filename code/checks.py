"""Independent algebra, coverage, identity and randomization sanity checks."""
from pathlib import Path
from itertools import combinations,product
from math import sqrt
import numpy as np
from scipy.linalg import expm
import json
import sim
from sim import I2 as I,X2 as X,Y2 as Y,Z2 as Z
from vqc import DATA,SEEDS
from vqe import project,Z12
from match import xor

def close(a,b):
    assert np.max(abs(np.asarray(a)-np.asarray(b)))<2e-10

def main():
    K=np.kron
    R=sim.build_rzz_matrix(2,0,1,.55)
    P=K(X,I)
    close(R.conj().T@P@R,P*np.cos(.55)-K(Y,Z)*np.sin(.55))
    C=sim.build_approx_cnot_matrix(2,0,1,.5)@sim.build_cnot_matrix(2,0,1)
    for obs in (K(I,X),K(Z,X)): close(C@obs,obs@C)
    U=expm(-1j*np.pi*K(Y,Z)/8)
    close(U.conj().T@P@U,(P+K(Z,Z))/sqrt(2))
    delta=K((X-Z)/sqrt(2),(I+Z)/2)
    for p in (0,.02,.1):
        a=delta
        for ops in ([K(g,I) for g in (X,Y,Z)],[K(I,g) for g in (X,Y,Z)]):
            a=(1-p)*a+p/3*sum(g@a@g for g in ops)
        l=1-4*p/3
        close(np.trace(P@U@a@U.conj().T),l-l*l)
    # A three-body parity shift invisible to all one- and two-body Z means.
    sign=(-1.)**np.array([(i>>1).bit_count() for i in range(16)])
    p=(1+sign)/16
    q=(1+.7*sign)/16
    j,k,l,tv,aff=project(p,q)
    close([j,k],[0,0])
    assert l>0 and tv>0 and aff<1
    rng=np.random.default_rng(52)
    p,e,f=[rng.dirichlet(np.ones(16)) for _ in range(3)]
    close(xor(xor(p,e),f),xor(xor(p,f),e))
    close(xor(xor(p,e),f)@Z12,(p@Z12)*(e@Z12)*(f@Z12))
    seeds=[]
    for n in (4,6,8):
        model=sim.QuantumSystem(n)
        theta=rng.normal(size=6*n)
        u=model.build_variational_unitary(theta)
        for j in range(n-1):
            v=sim.build_variational_unitary_at_pair(model,theta,j,.5)
            w=sim.build_approx_cnot_matrix(n,j,j+1,.5)@model.ring_cnots[j].conj().T
            tail=np.eye(2**n)
            for gate in model.ring_cnots[j+1:]:
                tail=gate@tail
            close(v@u.conj().T,tail@w@tail.conj().T)
        schedules=[sim.build_overlapping_tomography_bases(n)]
        if n>4:
            schedules.append(json.loads((DATA/'covers.json').read_text())[str(n)])
            sched=json.loads((DATA/'derand.json').read_text())[str(n)]
            schedules.append([''.join('ZXY'[(u//(3**j))%3] for j in reversed(range(n))) for u in sched])
            schedules.append(json.loads((DATA/f'vqc_{n}_8100.json').read_text())['greedy'])
            for seed in SEEDS:
                for left in range(n-1):
                    for rep in range(5):
                        off=((((n*20+seed-8100)*8+left)*5+rep)*240)
                        for base in [0,10000000]:
                            seeds.extend(((base+off+np.arange(240,dtype=np.int64))*2654435761)%(2**31))
        for bases in schedules:
            assert all(set((s[i],s[j]) for s in bases)==set(product('XYZ',repeat=2)) for i,j in combinations(range(n),2))
            print(n,len(set(bases)),'distinct settings, all local axis pairs present')
    assert len(seeds)==len(set(seeds))==345600
    print('Algebra, coverage, parity and distinct random stream checks passed.')

if __name__=='__main__': main()

