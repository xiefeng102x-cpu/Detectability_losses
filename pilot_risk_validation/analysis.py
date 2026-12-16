"""Whole-circuit inference. No refitting on either evaluation family."""
from pathlib import Path
import os,sys
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[v]='1'
import numpy as np,pandas as pd,hashlib,json
from sklearn.metrics import roc_auc_score,average_precision_score
R=Path(__file__).resolve().parent;O=R/'results'
def read(p):return pd.read_csv(p,float_precision='round_trip')
def load():
    a=read(R/'choices.csv')
    b=pd.concat([read(p) for p in sorted((R/'ledgers').glob('*.csv'))])
    d=a.merge(b,how='inner',on='id',validate='1:1').sort_values(['seed','edge','case','rep']).reset_index(drop=True)
    assert len(d)==len(b)==len(a)==13568 and not d.duplicated(['seed','case','edge','rep']).any()
    assert d[d.case==0].y.eq(1).all()
    assert d.groupby('family').seed.nunique().to_dict()=={'chain':40,'ladder':32}
    cols=['Q80','F','B','Q120','soft']
    assert (d[cols].ge(1)&d[cols].le(1000)).all().all()
    d[cols]=(d[cols]<=50).astype(int)
    for c in ['blind','weak','prior','weighted','pilot','joint','ratio']:
        for other in ['Q80','B']:
            d[c+'_'+other]=np.where(d['warn_'+c]==1,d[other],d.F)
    d['old']=np.where(d.old_B,d.B,d.F)
    d['neg_ratio']=-d.ratio;d['warn_neg_ratio']=d['warn_ratio']
    return d
class Clusters:
    def __init__(self,a):
        self.a=a
        self.n=a.seed.nunique()
        self.idx=np.unique(a.seed,return_inverse=True)[1].ravel()
        self.w=np.vstack((np.ones((1,self.n)),np.random.default_rng([6121626,self.n]).multinomial(self.n,[1/self.n]*self.n,10000)))
    def total(self,v):
        return self.w@np.bincount(self.idx,weights=np.asarray(v,float),minlength=self.n)
    def rate(self,v,mask=None):
        if mask is None:mask=np.ones(len(self.idx))
        with np.errstate(invalid='ignore',divide='ignore'):
            return self.total(np.asarray(v)*np.asarray(mask))/self.total(mask)
    def auc(self,score,mask=None):
        y=self.a.y.to_numpy().astype(bool)
        m=np.ones(len(y),bool) if mask is None else np.asarray(mask)
        x=np.array(score)
        neg=(~y)&m; pos=y&m
        if not pos.any() or not neg.any():return np.full(len(self.w),np.nan)
        mat=np.zeros((self.n,self.n))
        for j in range(self.n):
            b=np.sort(x[neg&(self.idx==j)])
            z=(np.searchsorted(b,x[pos],'left')+np.searchsorted(b,x[pos],'right'))*.5
            mat[:,j]=np.bincount(self.idx[pos],weights=z,minlength=self.n)
        with np.errstate(invalid='ignore',divide='ignore'):v=np.sum((self.w@mat)*self.w,axis=1)/(self.total(pos)*self.total(neg))
        assert abs(v[0]-roc_auc_score(y[m],x[m]))<1e-12
        return v
def summary(val):
    q=np.nanquantile(val[1:],[.025,.975,.05/6,1-.05/6])
    return [val[0],*q,np.isfinite(val[1:]).sum()]
fields=['value','lo95','hi95','lo_adj','hi_adj','valid_boot']
def matched(c,score,warning):
    a=c.a
    # Every fit/edge/shift block consists of four independent pilots.
    ix=c.idx.reshape(-1,4)
    assert np.all(ix==ix[:,0:1])
    y=a.y.to_numpy().reshape(-1,4).astype(bool)
    x=np.asarray(score).reshape(-1,4)
    w=np.asarray(warning).reshape(-1,4).astype(bool)
    mask=y[:,:,None]&~y[:,None,:]
    diff=x[:,:,None]-x[:,None,:]
    wins=(mask*((diff>0)+.5*(diff==0))).sum((1,2))
    pairs=mask.sum((1,2))
    def sumby(v):return c.w@np.bincount(ix[:,0],weights=v,minlength=c.n)
    out={}
    with np.errstate(invalid='ignore',divide='ignore'):
        out['matched_auc']=sumby(wins)/sumby(pairs)
        both=w.any(1)&(~w).any(1)
        for method in ['B','Q80']:
            delta=(a[method]-a.F).to_numpy().reshape(-1,4)
            d=(delta*w).sum(1)/w.sum(1)-(delta*~w).sum(1)/(~w).sum(1)
            out['matched_'+method]=sumby(np.where(both,d,0))/sumby(both)
    return out,int(pairs.sum()),int(both.sum())
def run():
    allrows=load()
    res=[];counts=[];power=[];cases=[];tests=[];ct=[]
    for fam,g in allrows.groupby('family'):
        a=g[g.case>0].reset_index(drop=True)
        b=g[g.case==0].reset_index(drop=True)
        nseed=a.seed.nunique()
        assert np.all(a.groupby(['seed','case','edge']).size()==4) and np.all(b.groupby(['seed','edge']).size()==12)
        c=Clusters(a);n=Clusters(b)
        def record(name,metric,v):res.append([fam,name,metric,*summary(v)])
        record('all','prevalence',c.rate(a.y))
        aucs={}
        for name in ['blind','weak','prior','weighted','pilot','joint','neg_ratio']:
            warn=a['warn_'+name].eq(1)
            score=a[name]
            y=a.y.eq(1)
            aucs[name]=c.auc(score)
            record(name,'AUC',aucs[name])
            for metric,val in [('sensitivity',c.rate(warn,y)),('specificity',c.rate(~warn,~y)),('PPV',c.rate(y,warn)),('risk_low',c.rate(y,~warn)),('coverage',c.rate(warn)),('risk_gap',c.rate(y,warn)-c.rate(y,~warn))]:
                record(name,metric,val)
            for method in ['Q80','B']:
                diff=a[method]-a.F
                hi=c.rate(diff,warn);lo=c.rate(diff,~warn)
                record(name,'high_'+method,hi);record(name,'low_'+method,lo);record(name,'interaction_'+method,hi-lo)
                if name=='blind' and method=='Q80':tests.append([fam,'interaction_Q80',*summary(hi-lo)])
            m,pairs,both=matched(c,score,warn)
            for k,v in m.items():record(name,k,v)
            counts.append([fam,name,len(a),int(y.sum()),int(warn.sum()),int((y&warn).sum()),int((~y&warn).sum()),int((~y&~warn).sum()),int((y&~warn).sum()),average_precision_score(y,score),pairs,both])
        tests.extend([[fam,'AUC',*summary(aucs['blind'])],[fam,'AUC_minus_peak',*summary(aucs['blind']-aucs['weak'])]])
        for p,q in [('blind','weak'),('blind','prior'),('joint','pilot'),('joint','blind'),('blind','neg_ratio')]:
            record(p,'AUC_minus_'+q,aucs[p]-aucs[q])
        methods=['F','B','Q80','soft','Q120','old']+[i+'_'+k for k in ['Q80','B'] for i in ['blind','weak','ratio','pilot','joint','prior','weighted']]
        for k in methods:
            power.append([fam,k,len(a),int(a[k].sum()),*summary(c.rate(a[k]))[:3],len(b),int(b[k].sum()),*summary(n.rate(b[k]))[:3]])
        for p in ['blind_Q80','joint_Q80','blind_B','joint_B','old']:
            for q in ['F','B','Q80','soft','Q120','ratio_Q80','weak_Q80','old','ratio_B','blind_Q80']:
                if p!=q:record(p,'minus_'+q,c.rate(a[p]-a[q]))
        for k in [1,2,3,4,5]:
            take=a.case.eq(k);v=a[take];high=v.warn_blind.eq(1)
            au=c.auc(a.blind,take)
            delta=a.Q80-a.F
            interaction=c.rate(delta,take&a.warn_blind.eq(1))-c.rate(delta,take&a.warn_blind.eq(0))
            cases.append([fam,k,len(v),v.y.sum(),*summary(au)[:3],high.sum(),v.loc[high,'y'].sum(),v.F.sum(),v.Q80.sum(),v.Q120.sum(),v.blind_Q80.sum(),*summary(interaction)[:3]])
        for name,frame,cl in [('alt',a,c),('null',b,n)]:
            for key,mask in [('high',frame.warn_blind==1),('low',frame.warn_blind==0),('zero',frame.y==1),('other',frame.y==0)]:
                if name=='null' and key in ['zero','other']:continue
                ct.append([fam,name,key,int(mask.sum()),int(frame.loc[mask,'y'].sum()) if name=='alt' else '',*[int(frame.loc[mask,k].sum()) for k in ['F','B','Q80','soft','Q120','blind_Q80']]])
                for k in ['F','Q80','blind_Q80']:record(name+'_'+key,'rate_'+k,cl.rate(frame[k],mask))
        for method in ['F','B','Q80','soft','Q120']:
            record('invariance',method+'_minus_F_zero',c.rate(a[method]-a.F,a.y==1))
            record('invariance',method+'_minus_F_other',c.rate(a[method]-a.F,a.y==0))
        a.groupby(['seed','case']).agg(n=('y','size'),zero=('y','sum'),warn=('warn_blind','sum'),focus=('F','sum'),wide=('Q80','sum'),policy=('blind_Q80','sum'),full=('Q120','sum')).to_csv(O/('by_fit_'+fam+'.csv'))
    def save(name,rows,cols):
        x=pd.DataFrame(rows,columns=cols);x.to_csv(O/(name+'.csv'),index=False)
        if name=='primary':print(x.to_string(index=False))
    save('primary',tests,['family','metric',*fields])
    save('intervals',res,['family','name','metric',*fields])
    save('risk',counts,'family name n n_zero n_warn TP FP TN FN average_precision matched_pairs mixed_warning_cells'.split())
    save('actions',power,'family policy n hits rate lower upper n_null false_alarms fpr fpr_lo fpr_hi'.split())
    save('by_case',cases,'family case n zero auc lo hi high high_zero F Q80 Q120 policy interaction interaction_lo interaction_hi'.split())
    save('strata',ct,'family sample group n zero F B Q80 soft Q120 blind_Q80'.split())
if __name__=='__main__':run()
