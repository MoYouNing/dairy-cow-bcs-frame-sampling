"""Fixed-prediction paired cow bootstrap and deterministic derived tables."""
from audit import OUT,DATES
from models import SEED
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pathlib import Path
RULES=['Median','Five','Rounded','Conditional']
N=5000
def weights(g,method='stratified'):
    ids,ix=np.unique(g.animal_id,return_inverse=True)
    s=g.groupby('animal_id').BCS.median().values
    st=np.where(s<=3,0,np.where(s<=3.5,1,2)) if method=='stratified' else np.zeros(len(s))
    rng=np.random.default_rng(SEED)
    W=np.zeros((N,len(ids)))
    for v in np.unique(st):
        j=np.flatnonzero(st==v)
        W[:,j]=rng.multinomial(len(j),np.full(len(j),1/len(j)),size=N)
    WW=W[:,ix];WW/=WW.sum(1,keepdims=True)
    return WW
def interval(z):return np.percentile(z,[2.5,97.5],axis=0)
def wilson(k,n):
    if n==0:return np.nan,np.nan,np.nan
    p=k/n;z=1.95996398454
    v=(p+z*z/(2*n))/(1+z*z/n)
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return p,max(0,v-h),min(1,v+h)
def main():
    key=['date','frame','animal_id','BCS','protocol','fold']
    d=pd.read_csv(OUT/'forest.csv')
    for tag in ['l1','cnn']:
        d=d.merge(pd.read_csv(OUT/(tag+'.csv')),on=key,how='left',validate='one_to_one')
        assert d.iloc[:,-1].notna().all(),tag
    d['test']=d.protocol.where(d.protocol.isin(['CV','Original']),d.protocol+'_'+d.fold)
    d.to_csv(OUT/'predictions.csv',index=False)
    diag=pd.read_csv(OUT/'diagnostics.csv')
    target=pd.read_csv(OUT/'audit.csv')
    target=target[target.status.eq('included')].copy()
    target['BCS']=target.BCS.astype(float)
    pd.crosstab([target.date,target.status],target.BCS).to_csv(OUT/'archive_scores.csv')
    metrics=[];diff=[];cells=[];checks=[];cov=[];sign=[]
    for test,g in d.groupby('test'):
        g=g.sort_values(['date','frame']).reset_index(drop=True)
        cols=[c for c in d.columns if c not in key+['test'] and g[c].notna().all()]
        y=g.BCS.values;X=g[cols].values
        e=X-y[:,None];a=abs(e);s=e**2
        mae=a.mean(0);rmse=np.sqrt(s.mean(0))
        W=weights(g)
        ba=W@a;br=np.sqrt(W@s)
        la,ua=interval(ba);lr,ur=interval(br)
        # Sensitivity to omitting score stratification
        W0=weights(g,'unstratified');ba0=W0@a;br0=np.sqrt(W0@s)
        for j,c in enumerate(cols):
            p=X[:,j]
            if np.ptp(p)>1e-10:
                rho=spearmanr(y,np.round(p,10))[0];slope,intercept=np.polyfit(p,y,1)
            else:rho=slope=intercept=np.nan
            err=e[:,j];bias=err.mean()
            mac=pd.Series(a[:,j]).groupby(y).mean().mean()
            metrics.append([test,c,len(y),g.animal_id.nunique(),mae[j],la[j],ua[j],rmse[j],lr[j],ur[j],
                  bias,rho,slope,intercept,np.mean(abs(err-bias)),np.mean(abs(err)<=.25+1e-12),mac,np.min(p),np.max(p)])
            for base in ['Median','One','Five','Rounded','MaskOne','Near3','CNNOne']:
                if base not in cols or base==c:continue
                k=cols.index(base)
                diff.append([test,c,base,mae[j]-mae[k],*interval(ba[:,j]-ba[:,k]),rmse[j]-rmse[k],*interval(br[:,j]-br[:,k]),
                            *interval(ba0[:,j]-ba0[:,k]),*interval(br0[:,j]-br0[:,k])])
            if c in RULES:
                for b in np.unique(y):
                    ix=y==b
                    cells.append([test,c,b,ix.sum(),a[ix,j].mean(),err[ix].mean(),a[ix,j].sum()/len(y),np.sum(p==b),np.sum(p[ix]==b)])
                for which in ['low','high']:
                    truth=(y<=3) if which=='low' else (y>=3.75)
                    flag=(p<=3) if which=='low' else (p>=3.75)
                    for metric,case,right in [('sens',truth,flag),('spec',~truth,~flag)]:
                        eligible=g.loc[case].drop_duplicates('animal_id').index
                        n=len(eligible);k=int(right[eligible].sum())
                        checks.append([test,c,which,metric,int(right[case].sum()),int(case.sum()),k,n,*wilson(k,n)])
                z=pd.crosstab(y,p) if c!='Five' else None
                if z is not None:z.to_csv(OUT/f'counts_{test}_{c}.csv')
        if test.startswith(('LODO','Pair')) or test=='CV':
            dd=g.merge(diag,on=['date','frame'],validate='one_to_one')
            for dt,u in dd.groupby('date'):
                for col in ['ridge_depth','zero','rest','foreground','cx','abs_shift','step_px','outside']:
                    for b in ['all','3.25']:
                        gg=u if b=='all' else u[u.BCS==3.25]
                        r=spearmanr(gg[col],gg.Five-gg.BCS)[0]
                        cov.append([test,dt,col,b,len(gg),r])
    for name,rows,hdr in [
        ('metrics',metrics,'test model n cows mae lo hi rmse rlo rhi bias rho slope intercept centered within macro min max'),
        ('differences',diff,'test model vs dmae lo hi drmse rlo rhi unstr_lo unstr_hi unstr_rlo unstr_rhi'),
        ('grade',cells,'test model grade n mae bias contribution predicted exact'),
        ('thresholds',checks,'test model threshold metric pass_correct pass_total correct total rate lo hi'),
        ('associations',cov,'test date variable grade n rho')]:
        pd.DataFrame(rows,columns=hdr.split()).to_csv(OUT/(name+'.csv'),index=False)
    for protocol in ['LODO','Pair','CV']:
        g=d[d.protocol==protocol].copy();g['err']=g.Five-g.BCS
        common=g.groupby(['date','BCS']).err.mean().unstack().dropna(axis=1)
        wt=g.BCS.value_counts().loc[common.columns];wt/=wt.sum()
        for dt,r in common.iterrows():
            u=g[g.date==dt]
            sign.append([protocol,dt,'|'.join(map(str,wt.index)),r@wt,r[3.25],u.err.mean(),u.err.abs().mean(),spearmanr(u.BCS,u.Five)[0]])
    pd.DataFrame(sign,columns='protocol date levels standardized at325 bias mae rho'.split()).to_csv(OUT/'standardized.csv',index=False)
    print('Complete',len(metrics),len(diff))
if __name__=='__main__':main()


