"""Independent arithmetic and key checks for the additional analyses. No raw images needed."""
from audit import OUT
import pandas as pd
import numpy as np
def read(s):return pd.read_csv(OUT/(s+'.csv'))
def agree(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-10,rtol=1.e-7,equal_nan=True)
def main():
    pred=read('predictions')
    ag=read('agreement')
    for r in ag.itertuples():
        g=pred[pred.test==r.test]
        y=g.BCS.to_numpy();x=g[r.model].to_numpy()
        r2=1-((y-x)**2).mean()/np.var(y)
        u,v=np.cov(y,x,ddof=0)
        cc=2*u[1]/(u[0]+v[1]+(y.mean()-x.mean())**2)
        slope=u[1]/v[1] if np.ptp(x)>1.e-10 else np.nan
        agree([r2,cc,slope],[r.r2,r.ccc,r.slope])
    p=read('prior_predictions');a=read('prior_standardized')
    assert len(a)==24 and len(p)==len(pred[pred.protocol.isin(['LODO','Pair'])])
    for r in a.itertuples():
        g=p[p.test==r.test]
        z=pred[pred.test==r.test].merge(g,on=['date','frame','animal_id','BCS','test'],validate='one_to_one')
        assert len(g)==len(z)==r.n_test
        agree(z.Five,z.Full)
        e=g[r.scheme]-g.BCS
        agree([e.mean(),e.abs().mean(),e[g.BCS==3.25].mean()],[r.bias,r.mae,r.b325])
        lv=[3.,3.25,3.5,3.75]
        n=pred[pred.protocol==r.test.split('_')[0]].BCS.value_counts().loc[lv]
        agree(np.average(e.groupby(g.BCS).mean().loc[lv],weights=n),r.standardized)
        w=[r.p300,r.p325,r.p350,r.p375]
        if r.scheme=='Uniform':agree(w,[.25]*4)
        if r.scheme=='Centered':agree(w,[.30,.45,.20,.05])
        if r.scheme!='Full':agree(np.dot(lv,w),r.train_mean)
    rep=read('refits')
    assert rep.groupby('test').size().eq(20).all() and len(rep)==160
    agree(rep.five-rep.one,rep.delta)
    b=read('balanced')
    assert len(b)==40 and b.n_train.eq(100).all()
    agree(b.train_mean,3.2675)
    sim=read('simultaneous')
    dif=read('differences')
    v=sim.merge(dif[dif.vs=='One'][['test','model','dmae']],validate='one_to_one')
    assert len(v)==32 and (v.lo<v.hi).all()
    agree(v.delta,v.dmae)
    inn=read('inner_predictions')
    for r in read('inner_results').itertuples():
        g=inn[inn.test==r.test]
        u=pred[pred.test==r.test].merge(g,on=['date','frame','animal_id','BCS','test','fold'],validate='one_to_one')
        assert len(g)==len(u)==r.n
        e=u.inner-u.BCS
        agree([abs(e).mean(),np.sqrt((e**2).mean()),abs(e).mean()-abs(u.Five-u.BCS).mean()],[r.mae,r.rmse,r.delta])
    t=read('cnn_training')
    assert len(t)==16 and (t.inner_train+t.validation==t.refit_n).all()
    assert (t.epochs<=t.stop).all() and t.epochs.between(1,60).all() and (t.stop<=60).all()
    assert pred[['CNNOne','CNNNear3','CNNWide3','CNNFive','CNNAll']].notna().all().all()
    bands=read('bands');ends=read('endpoints')
    agree(ends.end_bins+ends.inner_bins,bands.filled*24*ends.frames)
    agree(ends.affected,bands.any_gap*ends.frames)
    cm=read('centroid_motion');cs=read('centroid_summary')
    agree(np.hypot(cm.x1-cm.x20,cm.y1-cm.y20),cm.distance)
    agree(cm.distance.median(),cs['median'].iloc[0])
    print('Verified agreement for',len(ag),'model summaries,',len(a),'training distributions, 40 equal-size fits, 160 refit contrasts, 32 simultaneous intervals, 16 network fits, profile ends and displacement.')
if __name__=='__main__':main()

