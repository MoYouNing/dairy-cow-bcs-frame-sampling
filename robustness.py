"""Sensitivity to dates, recording order and repeated passages per animal."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from audit import CACHE,OUT,DATES
from models import fit,SC
from stats_bcs import weights,interval
def main():
    data=pd.read_csv(OUT/'passages.csv')
    y=data.BCS.values
    X=np.load(CACHE/'features.npz')['raw']
    x=np.median(X[:,SC['Five']],axis=1)
    x20=np.nanmedian(X,axis=1)
    order=np.column_stack([pd.get_dummies(data.date).values,data.frame.values])
    allfolds=[]
    for typ,g in [('Full dates 1-3',data[data.date!=DATES[-1]]),('Four dates',data)]:
        for i,(tr,te) in enumerate(GroupKFold(5).split(g,groups=g.animal_id)):
            allfolds.append((typ,i+1,tr,te))
    rows=[]
    for typ,k,tr,te in allfolds:
        assert set(data.animal_id.iloc[tr]).isdisjoint(data.animal_id.iloc[te])
        o=data.iloc[te].copy().assign(analysis=typ,fold=k,ntrain=len(tr))
        o['Median']=np.median(y[tr]);o['DateMedian']=o.date.map(data.iloc[tr].groupby('date').BCS.median())
        for label,z in [('One',X[:,10]),('Five',x),('All',x20),('DateFolder',order)]:
            o[label]=fit(z,y,tr,te)
        rows.append(o)
    out=pd.concat(rows)
    out.to_csv(OUT/'robust_predictions.csv',index=False)
    rec=[]
    for typ,g in out.groupby('analysis'):
        W=weights(g)
        for label in ['Median','DateMedian','One','Five','All','DateFolder']:
            if g[label].isna().any():continue
            e=g[label]-g.BCS;other=(g.One-g.BCS).abs()
            lo,hi=interval(W@e.abs().values)
            dl,du=interval(W@(e.abs()-other).values)
            rec.append([typ,len(g),g.animal_id.nunique(),label,e.abs().mean(),lo,hi,np.sqrt(np.mean(e**2)),e.abs().mean()-other.mean(),dl,du])
    summ=pd.DataFrame(rec,columns='analysis n cows model mae low high rmse delta_one dlo dhi'.split())
    summ.to_csv(OUT/'robust_metrics.csv',index=False)
    print(summ.round(4).to_string(index=False))
    four=out[out.analysis=='Four dates'].copy()
    records=[]
    for dt,g in [*four.groupby('date'),('All',four)]:
        for model in ['Median','DateMedian','One','Five','All','DateFolder']:
            ae=(g[model]-g.BCS).abs()
            records.append([dt,model,len(g),g.animal_id.nunique(),ae.mean(),ae.groupby(g.animal_id).mean().mean()])
    pd.DataFrame(records,columns='date model passages cows mae cow_mae'.split()).to_csv(OUT/'grouped_by_date.csv',index=False)
if __name__=='__main__':main()

