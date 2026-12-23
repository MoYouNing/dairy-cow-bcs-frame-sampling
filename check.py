"""Check cohort integrity, leakage, baselines and reported metrics independently of fitting."""
from audit import OUT,DATES
import pandas as pd
import numpy as np
def main():
    p=pd.read_csv(OUT/'passages.csv')
    d=pd.read_csv(OUT/'predictions.csv')
    a=pd.read_csv(OUT/'audit.csv')
    mm=pd.read_csv(OUT/'metrics.csv')
    delta=pd.read_csv(OUT/'differences.csv')
    assert not p.duplicated(['date','frame']).any()
    assert a.rows.sum()==25700 and (a.status=='included').sum()==len(p)
    groups=[]
    for name,g in d.groupby('protocol'):
        pp=p if name in ('LODO','CV') else p[p.date.isin(DATES[:2])]
        assert len(g)==len(pp) and not g.duplicated(['date','frame']).any()
        if name in ('CV','Original'):assert g.groupby('animal_id').fold.nunique().max()==1
        for f,te in g.groupby('fold'):
            ids=set(te.animal_id)
            if name in ('CV','Original'):
                tr=g[g.fold!=f]
            else:
                assert set(te.date)=={f}
                tr=pp[(pp.date!=f)&~pp.animal_id.isin(ids)]
            assert ids.isdisjoint(tr.animal_id)
            np.testing.assert_allclose(te.Median,np.median(tr.BCS))
            np.testing.assert_allclose(te.Mean,tr.BCS.mean())
            np.testing.assert_allclose(te.DateMean,te.date.map(tr.groupby('date').BCS.mean()),equal_nan=True)
            np.testing.assert_allclose(te.Rounded,np.rint(te.Five*4)/4)
            assert te.Conditional.isin(tr.BCS).all()
            groups.append((name,f,len(tr),len(te),tr.animal_id.nunique(),len(ids)))
    saved=pd.read_csv(OUT/'splits.csv')
    assert set(groups)==set(saved.iloc[:,:6].itertuples(index=False,name=None))
    for r in mm.itertuples():
        g=d[d.test==r.test]
        e=g[r.model].values-g.BCS.values
        assert np.isfinite(e).all()
        np.testing.assert_allclose([r.mae,r.rmse,r.bias,r.within,r.macro],
            [np.mean(abs(e)),np.sqrt(np.mean(e*e)),np.mean(e),np.mean(abs(e)<=.25+1e-12),
             np.mean([abs(e[g.BCS.values==q]).mean() for q in np.unique(g.BCS)])],atol=1e-12)
    m=mm.set_index(['test','model'])
    for r in delta.itertuples():
        x=m.loc[r.test,r.model];y=m.loc[r.test,r.vs]
        np.testing.assert_allclose([r.dmae,r.drmse],[x.mae-y.mae,x.rmse-y.rmse],atol=1e-12)
    for k,v in {'One':.1284,'Five':.1268,'All':.1264,'Median':.1175,'Rounded':.1114,'Conditional':.1080}.items():
        assert round(m.loc[('Original',k),'mae'],4)==v
    assert len(p)==1283 and p.animal_id.nunique()==1025
    assert list(p.groupby('date').size().reindex(DATES))==[142,226,251,664]
    assert a[['depth','rgb','decoded','matched_times']].eq(20).all().all()
    assert len(pd.read_csv(OUT/'unmatched.csv'))==0
    report=pd.read_csv(OUT/'grouped_by_date.csv')
    rb=pd.read_csv(OUT/'robust_predictions.csv')
    rb=rb[rb.analysis=='Four dates']
    for r in report.itertuples():
        g=rb if r.date=='All' else rb[rb.date==r.date]
        err=(g[r.model]-g.BCS).abs()
        np.testing.assert_allclose([r.mae,r.cow_mae],[err.mean(),err.groupby(g.animal_id).mean().mean()])
    pair=rb.merge(d[d.test=='CV'],on=['date','frame','animal_id','BCS'],validate='one_to_one')
    assert len(pair)==len(p)
    for key in ('Median','One','Five','All'):
        np.testing.assert_allclose(pair[key+'_x'],pair[key+'_y'],atol=1.e-10)
    f=d[d.protocol=='CV'][['date','frame','animal_id','BCS','fold']].copy()
    f['stratum']=pd.cut(f.groupby('animal_id').BCS.transform('median'),[-np.inf,3,3.5,np.inf],labels=['low','middle','high'])
    f.sort_values(['date','frame']).to_csv(OUT/'folds.csv',index=False)
    print('Verified',len(p),'passages,',p.animal_id.nunique(),'animals,',len(groups),'splits,',len(mm),'model summaries and',len(delta),'paired differences.')
if __name__=='__main__':main()

