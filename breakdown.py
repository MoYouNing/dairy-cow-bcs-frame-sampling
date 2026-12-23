"""Descriptive contrasts used in Sections 3.1–3.3. Run after stats_bcs.py."""
from audit import OUT,DATES
import pandas as pd
import numpy as np
def main():
    data=pd.read_csv(OUT/'predictions.csv')
    g=data[data.test=='CV'].copy()
    files=pd.read_csv(OUT/'timestamps.csv')
    f=files[files.position==1][['date','frame','ms']]
    ordered=g[g.date==DATES[-1]].merge(f,on=['date','frame'],validate='one_to_one').sort_values('frame')
    assert len(ordered)==664 and (np.diff(ordered.ms)>0).all()
    quartiles=np.arange(len(ordered))//166+1
    order=ordered.assign(quarter=quartiles,upper=(ordered.BCS>4)).groupby('quarter').agg(
        first_folder=('frame','min'),last_folder=('frame','max'),passages=('BCS','size'),
        above_four=('upper','sum'),mean_BCS=('BCS','mean'))
    assert order.above_four.sum()==133 and order.above_four.iloc[-1]==117
    order.to_csv(OUT/'recording_quarters.csv')
    results=[]
    for subset,s in [('All',g),('BCS 3.25',g[g.BCS==3.25]),('Other grades',g[g.BCS!=3.25])]:
        for key in ['Median','Five','Rounded','Conditional']:
            e=(s[key]-s.BCS).abs()
            results.append([subset,key,len(s),e.mean(),e.sum(),(e<=.25+1e-12).sum(),(e<1e-12).sum()])
    res=pd.DataFrame(results,columns='subset model n mae absolute_error_sum within_quarter exact'.split())
    res.to_csv(OUT/'output_breakdown.csv',index=False)
    vals=res[res.subset=='All'].set_index('model')
    assert vals.loc['Conditional','exact']==615
    assert vals.loc['Median','within_quarter']==963 and vals.loc['Five','within_quarter']==960
    assert len(g)==1283 and len(g[g.BCS==3.25])==475 and g.BCS.between(3,3.5).sum()==938
    assert (g.Conditional==3.25).sum()==574 and ((g.BCS==3)&(g.Conditional==3.25)).sum()==79
    assert len(files.merge(g[['date','frame']],on=['date','frame'],validate='many_to_one'))==25660
    last=data[data.test=='LODO_'+DATES[-1]]
    assert len(last)==664 and last.Five.max()<3.75 and (last.BCS>=3.75).sum()==308
    ratio=(vals.mae.Five-vals.mae.Rounded)/(vals.mae.Five-vals.mae.Conditional)
    print(order);print(res.to_string(index=False))
    print('Rounding share = %.4f%%' % (100*ratio))
if __name__=='__main__':main()
