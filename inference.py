"""Supplementary inference on predictions. Fixed 32-contrast family and fit controls."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import pandas as pd
from audit import OUT,CACHE,DATES
from models import SC,splits,SEED
from stats_bcs import weights
from refit import predict,label,LEVELS,REPEATS
from joblib import Parallel,delayed
B=100000
def balanced(d,raw):
    y=d.BCS.values
    x=np.nanmedian(raw[:,SC['Five']],axis=1)
    res=[]
    for name,f,tr,te in splits(d):
        if name!='Pair':continue
        # Post hoc overlap counts for the two original eligible training sets. For each,
        # draw 16,64,17 and 3 passages respectively from its four shared grades.
        for k in range(REPEATS):
            rng=np.random.default_rng(8931+k)
            idx=np.sort(np.concatenate([rng.choice(tr[y[tr]==v],n,replace=False) for v,n in zip(LEVELS,[16,64,17,3])]))
            assert len(idx)==100 and set(d.animal_id.iloc[idx]).isdisjoint(d.animal_id.iloc[te])
            res.append((label(name,f),k,idx,te))
    def run(item):
        name,k,idx,te=item
        v=predict(x,y,idx,te,8931+k)
        e=v-y[te]
        return [name,k+1,8931+k,len(idx),len(np.unique(d.animal_id.iloc[idx])),y[idx].mean(),e[y[te]==3.25].mean(),e.mean(),np.abs(e).mean()]
    pd.DataFrame(Parallel(n_jobs=4)(delayed(run)(v) for v in res),
        columns='test replicate seed n_train cows train_mean b325 bias mae'.split()).to_csv(OUT/'balanced.csv',index=False)
def main():
    pred=pd.read_csv(OUT/'predictions.csv')
    m=pd.read_csv(OUT/'metrics.csv')
    extra=[];adj=[];edge=[];comp=[]
    rob=pd.read_csv(OUT/'robust_predictions.csv')
    inner=pd.read_csv(OUT/'inner_predictions.csv')
    for test,g in pred.groupby('test'):
        g=g.sort_values(['date','frame']).reset_index(drop=True)
        y=g.BCS.to_numpy()
        for c in m[m.test==test].model:
            z=g[c].values
            r2=1-((y-z)**2).sum()/((y-y.mean())**2).sum()
            ccc=2*np.mean((z-z.mean())*(y-y.mean()))/(np.var(y)+np.var(z)+(z.mean()-y.mean())**2)
            if np.ptp(z)<1.e-10:ccc=0.
            extra.append([test,c,r2,ccc])
        x=g.merge(inner[inner.test==test][['date','frame','inner']],on=['date','frame'],validate='one_to_one')
        assert len(x)==len(g);np.testing.assert_allclose(x.BCS,y)
        diff=np.abs(x.inner-y)-np.abs(x.Five-y)
        W=weights(g)
        edge.append([test,len(x),abs(x.inner-y).mean(),np.mean((x.inner-y)**2)**.5,diff.mean(),*np.percentile(W@diff.to_numpy(),[2.5,97.5])])
        if test=='CV':
            u=g.merge(rob[rob.analysis=='Four dates'][['date','frame','DateFolder','DateMedian']],on=['date','frame'],validate='one_to_one')
            for c in ['DateFolder','DateMedian']:
                de=np.abs(u.Five-y)-np.abs(u[c]-y)
                comp.append([test,c,de.mean(),*np.percentile(W@de.to_numpy(),[2.5,97.5])])
        models=['Near3','Wide3','Five','All']
        vals=np.abs(g[models].values-y[:,None])-np.abs(g.One.values-y)[:,None]
        ids,idx=np.unique(g.animal_id,return_inverse=True)
        a=g.groupby('animal_id').BCS.median().values
        stratum=np.where(a<=3,0,np.where(a<=3.5,1,2))
        sums=np.zeros((len(ids),4));np.add.at(sums,idx,vals)
        sizes=np.bincount(idx).astype(float)
        rng=np.random.default_rng(SEED);Boot=[]
        for batch in range(B//1000):
            mat=np.zeros((1000,len(ids)))
            for s in np.unique(stratum):
                j=np.flatnonzero(stratum==s)
                mat[:,j]=rng.multinomial(len(j),np.full(len(j),1/len(j)),size=1000)
            Boot.append((mat@sums)/(mat@sizes)[:,None])
        lo,hi=np.quantile(np.vstack(Boot),[.025/32,1-.025/32],axis=0)
        for k,c in enumerate(models):adj.append([test,c,vals[:,k].mean(),lo[k],hi[k]])
    assert len(adj)==32
    pd.DataFrame(adj,columns='test model delta lo hi'.split()).to_csv(OUT/'simultaneous.csv',index=False)
    pd.DataFrame(edge,columns='test n mae rmse delta lo hi'.split()).to_csv(OUT/'inner_results.csv',index=False)
    pd.DataFrame(comp,columns='test comparator delta lo hi'.split()).to_csv(OUT/'context.csv',index=False)
    m.merge(pd.DataFrame(extra,columns=['test','model','r2','ccc']),validate='one_to_one').to_csv(OUT/'agreement.csv',index=False)
    prior=pd.read_csv(OUT/'prior.csv')
    rows=[]
    for protocol in ['LODO','Pair']:
        g=pred[pred.protocol==protocol]
        w=g.BCS.value_counts().loc[LEVELS].values.astype(float);w/=w.sum()
        for r in prior[prior.test.str.startswith(protocol)].itertuples():
            rows.append([r.test,r.scheme,np.dot(w,[r.b300,r.b325,r.b350,r.b375])])
    prior.merge(pd.DataFrame(rows,columns=['test','scheme','standardized']),validate='one_to_one').to_csv(OUT/'prior_standardized.csv',index=False)
    balanced(pd.read_csv(OUT/'passages.csv'),np.load(CACHE/'features.npz')['raw'])
    print('Finished agreement, family intervals, matched training sets and context controls.')
if __name__=='__main__':main()

