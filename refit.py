"""Training-distribution controls, edge ablation and refitting sensitivity."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from joblib import Parallel,delayed
from audit import CACHE,OUT,DATES
from models import splits,SC,SEED
LEVELS=np.array([3.,3.25,3.50,3.75])
REPEATS=20
def predict(x,y,tr,te,seed,weights=None):
    imp=SimpleImputer(strategy='median').fit(x[tr])
    reg=ExtraTreesRegressor(n_estimators=400,min_samples_leaf=4,bootstrap=False,
        max_features=1.,criterion='squared_error',random_state=seed,n_jobs=1)
    return reg.fit(imp.transform(x[tr]),y[tr],sample_weight=weights).predict(imp.transform(x[te]))
def label(name,f):
    return name if name in ('CV','Original') else name+'_'+f
def controls(d,x,y):
    rows=[];cases=[];edge=[]
    ref=pd.read_csv(OUT/'forest.csv',dtype={'fold':str})
    for name,f,tr,te in splits(d):
        test=label(name,f)
        tmp=d.iloc[te].copy().assign(test=test,fold=f)
        # Keep ridge and offsets 1 to 5 in each of five bands.
        tmp['inner']=predict(x[:,np.arange(40)%8<=5],y,tr,te,SEED)
        edge.append(tmp)
        if name not in ['LODO','Pair']: continue
        pred=d.iloc[te].copy().assign(test=test)
        yy=y[te]
        for scheme,w in [('Full',None),('Support',None),('Uniform',[.25]*4),('Centered',[.30,.45,.20,.05])]:
            idx=tr if scheme=='Full' else tr[np.isin(y[tr],LEVELS)]
            counts=np.array([np.sum(y[idx]==v) for v in LEVELS])
            assert counts.min()>0 and set(d.animal_id.iloc[idx]).isdisjoint(d.animal_id.iloc[te])
            wt=np.ones(len(idx)) if w is None else np.array(w)[np.searchsorted(LEVELS,y[idx])]*len(idx)/counts[np.searchsorted(LEVELS,y[idx])]
            masses=np.array([wt[y[idx]==v].sum() for v in LEVELS])/wt.sum()
            if w is not None: np.testing.assert_allclose(masses,w)
            p=predict(x,y,idx,te,SEED,wt)
            if scheme=='Full':
                np.testing.assert_allclose(p,ref[(ref.protocol==name)&(ref.fold==f)].Five,atol=1.e-10)
            pred[scheme]=p
            e=p-yy
            common=np.array([e[yy==v].mean() for v in LEVELS])
            rows.append([test,scheme,len(idx),d.animal_id.iloc[idx].nunique(),*counts,*masses,np.average(y[idx],weights=wt),
                 wt.sum()**2/(wt@wt),len(te),sum(yy==3.25),e.mean(),np.mean(abs(e)),*common,common.mean()])
        cases.append(pred)
    pd.DataFrame(rows,columns=('test scheme n_train n_cow n300 n325 n350 n375 p300 p325 p350 p375 train_mean n_eff n_test test325 bias mae b300 b325 b350 b375 equal_bias').split()).to_csv(OUT/'prior.csv',index=False)
    pd.concat(cases).to_csv(OUT/'prior_predictions.csv',index=False)
    pd.concat(edge).to_csv(OUT/'inner_predictions.csv',index=False)
    print('controls complete',flush=True)
def rep(r,d,a,x,y):
    seed=7301+r
    rng=np.random.default_rng(seed)
    rows=[]
    def contrast(name,folds):
        vals=[]
        for tr,te in folds:
            assert set(d.animal_id.iloc[tr]).isdisjoint(d.animal_id.iloc[te])
            val=np.column_stack([y[te],predict(a,y,tr,te,seed),predict(x,y,tr,te,seed),np.full(len(te),np.median(y[tr]))])
            vals.append(val)
        v=np.vstack(vals)
        m=np.abs(v[:,1:]-v[:,:1]).mean(0)
        rows.append([name,r+1,seed,len(v),*m,m[1]-m[0],m[1]-m[2]])
    for name,g in [('CV',d),('Original',d[d.date.isin(DATES[:2])])]:
        folds=[]
        for test_ids in np.array_split(rng.permutation(np.unique(g.animal_id)),5):
            hit=g.animal_id.isin(test_ids)
            folds.append((g.index[~hit],g.index[hit]))
        contrast(name,folds)
    for name,f,tr,te in splits(d):
        if name in ('LODO','Pair'):
            ids=np.unique(d.animal_id.iloc[tr])
            keep=rng.permutation(ids)[:int(np.floor(.8*len(ids)))]
            contrast(label(name,f),[(tr[d.animal_id.iloc[tr].isin(keep).values],te)])
    return rows
def main():
    d=pd.read_csv(OUT/'passages.csv');y=d.BCS.values
    raw=np.load(CACHE/'features.npz')['raw']
    a=raw[:,10]
    x=np.nanmedian(raw[:,SC['Five']],axis=1)
    controls(d,x,y)
    out=Parallel(n_jobs=6,verbose=10)(delayed(rep)(r,d,a,x,y) for r in range(REPEATS))
    df=pd.DataFrame(sum(out,[]),columns='test rep seed n one five median delta vs_median'.split())
    df.to_csv(OUT/'refits.csv',index=False)
    print(df.groupby('test').delta.agg(['min','median','max']))
if __name__=='__main__':main()

