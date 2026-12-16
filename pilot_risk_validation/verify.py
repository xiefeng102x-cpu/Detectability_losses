"""Recreate all blinded decisions and verify counts and locked files without editing the data."""
import csv,io,hashlib,json,sys
from pathlib import Path
import numpy as np
from decide import decisions
r=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    lock=json.loads((r/'locked.json').read_text())
    stored=json.loads((r/'commit.json').read_text())
    for d in [lock['hashes'],stored]:
        for n,h in d.items():
            if sha(r/n)!=h:raise ValueError(n)
    print(len(lock['hashes']),'plan, models and inputs verified;',len(stored),'decision-stage hashes verified')
    ls=[]
    for f in sorted((r/'pilots').glob('*.npz')):ls.extend(decisions(f,lock))
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(ls[0].keys()))
    w.writeheader();w.writerows(ls)
    assert (r/'choices.csv').read_bytes()==buf.getvalue().encode()
    print(len(ls),'recomputed decisions identical at byte level')
    index={v['id']:v for v in ls}
    assert len(index)==13568
    counts={}
    allseen=set()
    for f in (r/'ledgers').glob('*.csv'):
        with f.open() as src:
            for z in csv.DictReader(src):
                uid=z['id']
                assert uid not in allseen
                allseen.add(uid)
                p=index[uid];k=z['family']
                if k not in counts:counts[k]=np.zeros(11,dtype=int)
                warn=p['warn_blind']
                y=int(z['y'])
                assert y==int(float(z['gap'])<1e-10)
                acts=[int(int(z[c])<=50) for c in ['F','Q80','Q120','soft']]
                act=acts[warn]
                if int(z['case'])==0:counts[k][-2:]+=[1,act]
                else:counts[k][:9]+=[1,y,warn,y*warn,*acts,act]
    assert set(index)==allseen
    assert counts['chain'].tolist()==[4000,658,1164,428,2764,3045,3434,3146,2964,2400,142]
    assert counts['ladder'].tolist()==[4480,1074,1280,664,3040,3237,3627,3385,3208,2688,136]
    with (r/'results/extra_null_trials.csv').open() as f:extra=list(csv.DictReader(f))
    assert len(set((line['seed'],line['rep']) for line in extra))==len(extra)==14400
    for k,truth in [('chain',430),('ladder',335)]:
        assert sum(int(x['policy'])<=50 for x in extra if x['family']==k)==truth
    print('Counts verified:',counts,'Extra nulls verified')
if __name__=='__main__':check()
