from design import *
import pandas as pd
from sklearn.linear_model import LogisticRegression
def train():
    df=pd.read_csv(R/'results/dev.csv',float_precision='round_trip')
    assert set(df.seed)==set(range(12000,12016)) and len(df)==1440
    models={}
    for name,cols in [('pilot',blind.P),('joint',blind.P+blind.G)]:
        v=df[cols].to_numpy(float)
        m=v.mean(0);s=v.std(0)+1e-8
        fit=LogisticRegression(C=.5,max_iter=3000,tol=1e-9).fit((v-m)/s,df.y)
        models[name]=dict(cols=cols,mu=m.tolist(),sd=s.tolist(),intercept=float(fit.intercept_[0]),beta=fit.coef_[0].tolist())
    scores=pd.DataFrame([blind.score(x,dict(models=models)) for x in df.to_dict('records')])
    return dict(models=models,cut=scores.quantile(2/3).to_dict())
if __name__=='__main__':
    assert not (R/'locked.json').exists()
    lock=train()
    print(lock['cut'])
    files=[R/x for x in ('PLAN.md','blind.py','design.py','freeze.py','run.py','decide.py','results/dev.csv','requirements.txt')]+list((R/'code').glob('*.py'))+list((R/'study').glob('*.*'))
    lock['hashes']={p.relative_to(R).as_posix():sha(p) for p in files}
    savejson(R/'locked.json',lock)
    print(sha(R/'locked.json'))
