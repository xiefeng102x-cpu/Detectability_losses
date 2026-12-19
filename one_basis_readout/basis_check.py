"""Check the parity count in every matched basis. One check per circuit/edge/change/basis."""
from simulate import *
from collections import Counter
def rank2(vec):
    piv={}
    for x in map(int,vec):
        while x:
            j=x.bit_length()-1
            if j not in piv:
                piv[j]=x
                break
            x^=piv[j]
    return len(piv)
def scan(job):
    f,s=job
    totals=Counter(); maxbad=0; minok=1.
    data=[]
    for i,c,u,v in make(f,s):
        if not c:continue
        W=v@u.conj().T
        for j,b in enumerate(bases):
            T=rotators[j].T
            B=T@W@T.conj().T
            z=abs(B)
            row,col=np.nonzero(z>1e-10)
            m=np.unique(row^col);rank=rank2(m)
            # Check each of 63 commutators by summing squared magnitudes of
            # entries between the +/- sectors. Do not use a support threshold here.
            P=(wal+1)*.5
            a=4*(((z*z)@P)*(1-P)+((z*z)@(1-P))*P).sum(0)
            norm=np.sqrt(a)
            silent=(norm<1e-10)
            assert np.all(silent|(norm>1e-8))
            count=int(sum(~silent))
            assert count==64-2**(6-rank)
            assert (count>0)==any(~silent[:6])
            totals[rank]+=1
            if any(silent):maxbad=max(maxbad,float(max(norm[silent])))
            if not all(silent):minok=min(minok,float(min(norm[~silent])))
            data.append(dict(seed=s,edge=i,case=c,basis=j,rank=rank,sensitive=count,mask=''.join('1' if x else '0' for x in silent)))
    labels={(z['edge'],z['case'],z['basis']):z for z in data}
    for z in load(out/f'{s}.csv'):
        if not int(z['case']):continue
        m=labels[int(z['edge']),int(z['case']),int(z['first'])]['mask']
        assert int(m[coords[int(z['k'])]])==int(z['y'])
    return data,totals,maxbad,minok
if __name__=='__main__':
    folder=r/'article'
    folder.mkdir(exist_ok=True)
    data=[];tot=Counter();mx=0;mn=1
    with ProcessPoolExecutor(2) as pool:
        for x,t,h,l in pool.map(scan,jobs):
            data+=x;tot+=t;mx=max(mx,h);mn=min(mn,l)
    assert len(data)==86400
    write(folder/'support.csv',data)
    info=dict(numbers_by_rank=tot,largest_zero=mx,smallest_nonzero=mn,commutators=len(data)*63)
    (folder/'support.json').write_text(json.dumps(info,indent=2))
    print(info)
