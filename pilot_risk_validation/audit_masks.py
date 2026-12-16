"""Exhaustive independent check of the generic structural feature matrices."""
from design import *
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli,Clifford
from itertools import product
rows=[]
for fam in ['dev','chain','ladder']:
    gates=ref(fam)
    input_paulis=[Pauli(la) for la in NAMES]
    generic=[]
    def append(locations,start):
        qc=QuantumCircuit(6)
        for g,a,b in gates[start:]:getattr(qc,g)(5-a,5-b)
        cl=Clifford(qc)
        for loc in locations:
            for letters in product('XYZ',repeat=len(loc)):
                s=['I']*6
                for i,c in zip(loc,letters):s[i]=c
                p=Pauli(''.join(s)).evolve(cl,frame='s')
                generic.append([1-int(p.commutes(q)) for q in input_paulis])
    singles=[(i,) for i in range(6)]
    append(singles,len(gates))
    for i in reversed(range(len(gates))):append([gates[i][1:]],i+1)
    append(singles,0)
    mask=blind.mask(NAMES,gates)[0]
    assert np.array_equal(generic,mask)
    rows.append(dict(family=fam,rows=mask.shape[0],cols=mask.shape[1],checked=mask.size))
print(rows)
writecsv(R/'results/masks.csv',rows)
