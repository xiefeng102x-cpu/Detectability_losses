"""Isolated decision runner. Inputs: ordered reference graph, schedule, pilot sums, fixed model."""
from pathlib import Path
import json,csv,sys,hashlib,numpy as np
import blind
def decisions(filename,lock):
    with np.load(filename,allow_pickle=False) as z:
        assert set(z.files)=={'sums','hits','names','gates','ids'}
        names=tuple(z['names'].tolist())
        gates=tuple((g,int(a),int(b)) for g,a,b in z['gates'].tolist())
        hits=z['hits']
        out=[]
        for uid,ab in zip(z['ids'],z['sums']):
            a,b=ab/hits
            k,s,x=blind.features(a,b,hits,names,gates)
            scores=blind.score(x,lock)
            choices=blind.act(scores,x,lock)
            out.append(dict(id=str(uid),k=k,sgn=s,pauli=names[k],peak=x['peak'],ratio=x['ratio'],**scores,**{'warn_'+i:v for i,v in choices.items()}))
    return out
if __name__=='__main__':
    r=Path(__file__).resolve().parent
    lock=json.loads((r/'locked.json').read_text())
    for f in ['blind.py','decide.py']:
        assert hashlib.sha256((r/f).read_bytes()).hexdigest()==lock['hashes'][f]
    rows=[]
    for f in sorted((r/'pilots').glob('*.npz')):rows.extend(decisions(f,lock))
    assert len(rows)==40*5*32+32*7*32==len(set(x['id'] for x in rows))
    path=r/'choices.csv'
    with path.open('x',encoding='utf8',newline='') as fd:
        w=csv.DictWriter(fd,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(len(rows),'committed decisions',hashlib.sha256(path.read_bytes()).hexdigest())
