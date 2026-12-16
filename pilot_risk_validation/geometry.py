"""Exploratory falsification: decoy reference wiring and no topology, identical pilot columns."""
from analysis import *
import itertools,blind
def alternative_score(m,u,k):
    # Matrix version of blind.features, using winner-zeroed u.
    keep=np.arange(len(u))
    best=u[keep,k].copy()
    z=u.copy();z[keep,k]=0
    frac=(m.sum(1)[None,:]-m[:,k].T)/152
    e=(z@m.T-z.sum(1,keepdims=True)*frac)/np.sqrt(304*frac*(1-frac)+1e-6)
    w=np.exp(np.clip(e,-8,8))
    q=np.sum(w*(1-m[:,k].T),axis=1)/w.sum(1)
    return np.log(q/(1-q))-.5*best
def unknown(names):
    x,z=blind.axes(names)
    return ((x.astype(int)@z.T+z.astype(int)@x.T)%2).astype(float)
def run():
    rows=[];scores=[]
    d=load()
    filemap={}
    for f in sorted((R/'pilots').glob('*.npz')):
        with np.load(f) as h:filemap[str(h['ids'][0])]=f
    rng=np.random.default_rng(40716)
    perms=list(itertools.permutations(range(6)))[1:]
    decoys=[perms[m] for m in rng.choice(len(perms),size=32,replace=False)]
    for fam,g in d.groupby('family'):
        a=g[g.case>0].copy()
        cache={}
        for token,file in filemap.items():
            if token not in set(g.id):continue
            with np.load(file) as h:
                names=tuple(h['names'].tolist());gates=tuple((s,int(i),int(j)) for s,i,j in h['gates'].tolist())
                u=h['sums'].astype(float)/h['hits']
                dev=u[:,1]-u[:,0]
                t2=dev.mean(1)**2/(dev.var(1,ddof=1)/40+1e-6)
                cache.update(zip(h['ids'],40*t2/(39+t2)))
        x=np.stack([cache[v] for v in a.id])
        k=a.k.to_numpy()
        assert np.array_equal(x.argmax(1),k)
        c=Clusters(a)
        real=alternative_score(blind.mask(names,gates)[0],x,k)
        assert np.allclose(real,a.blind,rtol=1e-11,atol=1e-11)
        generic=alternative_score(unknown(names),x,k)
        s_real=c.auc(real)
        s_generic=c.auc(generic)
        m0=matched(c,real,a.warn_blind)[0]['matched_auc']
        m1=matched(c,generic,a.warn_blind)[0]['matched_auc']
        auc=[];ms=[]
        for order in decoys:
            p=tuple((s,order[i],order[j]) for s,i,j in gates)
            alt=alternative_score(blind.mask(names,p)[0],x,k)
            value=c.auc(alt);auc.append(value)
            mm=matched(c,alt,a.warn_blind)[0]['matched_auc'];ms.append(mm)
            scores.append([fam,''.join(str(i) for i in order),value[0],mm[0]])
        average=np.mean(auc,axis=0)
        for key,v in [('real',s_real),('output_only',s_generic),('wrong_graph',average),('minus_output_only',s_real-s_generic),('minus_wrong_graph',s_real-average),('matched_minus_output_only',m0-m1),('matched_minus_wrong_graph',m0-np.mean(ms,axis=0))]:
            rows.append([fam,key,*summary(v)])
    pd.DataFrame(scores,columns=['family','permutation','auc','matched']).to_csv(O/'permutations.csv',index=False)
    r=pd.DataFrame(rows,columns=['family','metric',*fields])
    print(r.round(5).to_string(index=False));r.to_csv(O/'geometry.csv',index=False)
if __name__=='__main__':run()
