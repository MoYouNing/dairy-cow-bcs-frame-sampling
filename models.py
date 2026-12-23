"""Run held-out models. Pass one of forest, l1, cnn. No training on any test animal."""
import warnings,sys
import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from audit import CACHE,OUT,DATES
SEED=481
SC={'One':[10],'Near3':[6,10,14],'Wide3':[2,10,18],'Five':[2,6,10,14,18],'All':list(range(20))}
def splits(d):
    for n,g in [('CV',d),('Original',d[d.date.isin(DATES[:2])])]:
        for i,(tr,te) in enumerate(GroupKFold(5).split(g,groups=g.animal_id)):
            yield n,str(i+1),tr,te
        for dt in g.date.unique():
            te=np.flatnonzero(g.date==dt)
            tr=np.flatnonzero((g.date!=dt)&~g.animal_id.isin(g.animal_id.iloc[te]))
            yield ('LODO' if n=='CV' else 'Pair'),dt,tr,te
def fit(x,y,tr,te,l1=False,quantile=False):
    imp=SimpleImputer(strategy='median').fit(x[tr])
    a=imp.transform(x[tr]);b=imp.transform(x[te])
    model=ExtraTreesRegressor(n_estimators=400,min_samples_leaf=4,max_features=1.,bootstrap=False,random_state=SEED,
              criterion='absolute_error' if l1 else 'squared_error',n_jobs=7).fit(a,y[tr])
    pred=model.predict(b)
    if not quantile:return pred
    # Pool terminal-node grade proportions, with each tree worth 1/400.
    u,v=model.apply(a),model.apply(b)
    levels,inv=np.unique(y[tr],return_inverse=True)
    P=np.zeros((len(te),len(levels)))
    for s,t in zip(u.T,v.T):
        cnt=np.bincount(s*len(levels)+inv,minlength=(s.max()+1)*len(levels)).reshape(-1,len(levels))[t]
        P+=cnt/cnt.sum(1,keepdims=True)
    P/=u.shape[1]
    np.testing.assert_allclose(P@levels,pred)
    return P@levels,levels[(P.cumsum(1)>=.5-1e-12).argmax(1)]
def main(branch):
    d=pd.read_csv(OUT/'passages.csv')
    arrays=np.load(CACHE/'features.npz')
    y=d.BCS.values
    assert list(d.date.unique())==DATES
    if branch=='cnn':
        from regularized import cnn,make_tensor
        (OUT/'cnn_training.csv').write_text('design,fold,inner_train,validation,val_cows,epochs,stop,validation_mae,refit_n\n')
        x=make_tensor(arrays['maps'],d)
    else:
        raw,masked=arrays['raw'],arrays['masked']
        assert len(d)==len(raw)
        aux=arrays['aux']
        # Count pixels outside the input filter across the original crop.
        qual=np.average(aux[:,:,:,2],axis=2,weights=[60,60,59,59,59])
        feats={}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            for k,idx in SC.items():
                feats[k]=np.nanmedian(raw[:,idx],axis=1)
                feats['Mask'+k]=np.nanmedian(masked[:,idx],axis=1)
        feats['Relative']=feats['Five'][:,np.arange(40)%8!=0]
        feats['Middle']=feats['Five'][:,8:32]
        feats['Quality']=raw[np.arange(len(d)),qual.argmin(1)]
        for j in [2,6,14,18]:feats['Pos'+str(j+1)]=raw[:,j]
    rows=[];info=[]
    for name,fold,tr,te in splits(d):

        assert set(d.animal_id.iloc[tr]).isdisjoint(d.animal_id.iloc[te])
        out=d.iloc[te].copy().assign(protocol=name,fold=fold)
        print(branch,name,fold,len(tr),len(te),flush=True)
        info.append([name,fold,len(tr),len(te),d.animal_id.iloc[tr].nunique(),d.animal_id.iloc[te].nunique(),np.median(y[tr]),y[tr].mean(),y[tr].min(),y[tr].max()])
        if branch=='cnn':out=out.assign(**cnn(tr,te,x,y,d,SC,name,fold))
        elif branch=='l1':out['L1']=fit(feats['Five'],y,tr,te,l1=True)
        elif branch=='forest':
            out['Median']=np.median(y[tr]);out['Mean']=y[tr].mean()
            out['DateMean']=out.date.map(d.iloc[tr].groupby('date').BCS.mean())
            for k,val in feats.items():
                if k=='Five':
                    out['Five'],out['Conditional']=fit(val,y,tr,te,quantile=True)
                    out['Rounded']=np.rint(4*out.Five)/4
                else:out[k]=fit(val,y,tr,te)
            vals=out[['Pos3','Pos7','One','Pos15','Pos19']]
            out['PredMean']=vals.mean(axis=1);out['PredMedian']=vals.median(axis=1)
        else:raise ValueError(branch)
        rows.append(out)
        pd.concat(rows).to_csv(OUT/(branch+'.csv'),index=False)
        if branch=='forest':pd.DataFrame(info,columns=['design','fold','train','test','train_ID','test_ID','median','mean','min','max']).to_csv(OUT/'splits.csv',index=False)
    print('done',branch,flush=True)
if __name__=='__main__':main(sys.argv[1])



