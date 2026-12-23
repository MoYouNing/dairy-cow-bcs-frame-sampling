"""Extract fixed and foreground-restricted profiles, quality measures and CNN maps."""
from concurrent.futures import ProcessPoolExecutor
import warnings
import numpy as np
import cv2
import pandas as pd
from audit import OUT,CACHE
cv2.setNumThreads(1)
edges=np.array([0,60,120,179,238,297])
def mask(z):
    # Select the near-depth component with most pixels in the central rectangle.
    near=((z>=1000)&(z<=1700)).astype('uint8')
    fg=cv2.morphologyEx(near,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,l=cv2.connectedComponents(fg,connectivity=8)
    hits=np.bincount(l[60:179,56:136].ravel(),minlength=n)
    return (l==(1+hits[1:].argmax())) if n>1 and hits[1:].sum()>0 else np.zeros_like(fg,dtype=bool)
def prof(a):
    # a is frames x rows x columns for one band
    bins=a.reshape(len(a),-1,24,8).transpose(0,2,1,3).reshape(len(a),24,-1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        p=np.nanmedian(bins,axis=2)
    nmiss=np.isnan(p).sum(1)
    for i in np.where((nmiss>0)&(nmiss<24))[0]:
        v=np.where(np.isfinite(p[i]))[0]
        p[i]=np.interp(np.arange(24),v,p[i,v])
    r=7+np.argmin(np.stack([np.convolve(row,np.ones(3)/3,"same")[7:17] for row in p]),axis=1)
    base=p[np.arange(len(p)),r]
    k=np.arange(1,8)
    sides=(p[np.arange(len(p))[:,None],r[:,None]-k]+p[np.arange(len(p))[:,None],r[:,None]+k])/2-base[:,None]
    return np.column_stack((base,sides)),nmiss,r
def process(arg):
    dt,f=arg
    path=CACHE/f'{dt}_{f}.npy'
    z=np.load(path)
    m=np.stack([mask(t) for t in z])
    keep=(z>=700)&(z<=2400)
    a=np.where(keep,z.astype(float),np.nan)
    b=np.where(m,z.astype(float),np.nan)
    maps=np.stack([cv2.resize(t,(48,72),interpolation=cv2.INTER_AREA)
         for t in np.nan_to_num((2401-a)/1701).astype('float32')])
    raw=[];masked=[];aux=[]
    for lo,hi in zip(edges,edges[1:]):
        v=a[:,lo:hi]; w=m[:,lo:hi]; dep=z[:,lo:hi]
        x,n,r=prof(v); y,n2,r2=prof(b[:,lo:hi])
        raw.append(x);masked.append(y)
        # share of ridge-bin pixels retained by proxy mask
        cover=w.reshape(len(w),hi-lo,24,8).mean(axis=(1,3))[np.arange(len(w)),r]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            top=np.nanpercentile(b[:,lo:hi],5,axis=(1,2))
        aux.append(np.column_stack([w.mean((1,2)),(dep==0).mean((1,2)),(~keep[:,lo:hi]).mean((1,2)),n,n2,r,cover,top,x[:,0]]))
    cx=m.sum(1)@np.arange(192)/np.maximum(1,m.sum((1,2)))
    return np.hstack(raw),np.hstack(masked),maps,np.stack(aux,1),cx
def main():
    d=pd.read_csv(OUT/'passages.csv')
    pairs=list(zip(d.date,d.frame))
    out=[]
    with ProcessPoolExecutor(6) as pool:
        for i,result in enumerate(pool.map(process,pairs,chunksize=5)):
            out.append(result)
            if i%150==0:print(i,flush=True)
    x,y,maps,aux,cx=[np.stack(t) for t in zip(*out)]
    np.savez(CACHE/'features.npz',raw=x,masked=y,maps=maps,aux=aux,cx=cx)
    print('Nonfinite features',np.isnan(x).sum(),np.isnan(y).sum(),'frames missing band',np.isnan(x).any(2).sum(),np.isnan(y).any(2).sum())
    a=pd.DataFrame(aux.reshape(-1,9),columns=['foreground','zero','outside','gaps','masked_gaps','ridge','coverage','near_p05','ridge_depth'])
    a['band']=np.tile(np.arange(1,6),20*len(d))
    a['date']=np.repeat(d.date.values,100);a['frame']=np.repeat(d.frame.values,100)
    a['position']=np.tile(np.repeat(np.arange(1,21),5),len(d))
    a['rest']=1-a.foreground-a.zero
    a['any_gap']=a.gaps.between(1,23)
    a['filled']=a.gaps.where(a.gaps<24,0)/24
    a['empty']=a.gaps.eq(24)
    a['masked_empty']=a.masked_gaps.eq(24)
    a['overlap']=a.coverage.ge(.5)
    a['top100']=a.overlap&((a.ridge_depth-a.near_p05).abs()<=100)
    a.loc[a['empty'],'ridge']=np.nan
    a['shift_px']=(a.ridge-11.5)*8
    a['abs_shift']=a.shift_px.abs()
    a['cx']=np.repeat(np.where(aux[:,:,:,0].sum(2)>0,cx-95.5,np.nan).ravel(),5)
    a['step_px']=a.groupby(['date','frame','band']).ridge.diff().abs()*8
    cols=['foreground','rest','zero','outside','any_gap','filled','empty','masked_empty','overlap','top100','ridge_depth','shift_px','abs_shift','cx','step_px']
    for name,keys in [('bands',['band']),('by_date',['date']),('by_position',['date','position']),('band_session',['date','band']),('diagnostics',['date','frame'])]:
        tab=a.groupby(keys)[cols].mean()
        tab.to_csv(OUT/(name+'.csv'))
        if name in ('bands','by_date'):print(tab.round(4).to_string())
    a.groupby(['band','gaps']).size().rename('bands').reset_index().to_csv(OUT/'gap_counts.csv',index=False)
    t=pd.read_csv(OUT/'timestamps.csv').merge(d[['date','frame']])
    times=t.pivot(index=['date','frame'],columns='position',values='ms')
    stats=[]
    for k,g in [('All',times),*list(times.groupby(level=0))]:
        for name,arr in [('gap',np.diff(g.values,axis=1).ravel()),('central_span',g[15]-g[7]),('spread_span',g[19]-g[3]),('total_span',g[20]-g[1]),('five_gap',np.diff(g[[3,7,11,15,19]].values,axis=1).ravel()),('effective_fps',19000/(g[20]-g[1]))]:
            stats.append([k,name,*np.percentile(arr,[0,25,50,75,100])])
    pd.DataFrame(stats,columns=['date','measure','min','q1','median','q3','max']).to_csv(OUT/'timing.csv',index=False)
    print('done')
if __name__=='__main__':main()



