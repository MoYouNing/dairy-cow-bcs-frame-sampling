"""Separate endpoint extension from interior interpolation and quantify image motion."""
import numpy as np
import pandas as pd
import cv2
from audit import OUT,CACHE
from features import mask,edges
def center(z):
    m=mask(z);q=cv2.moments(m.astype('uint8'))
    if not q['m00']:return np.nan,np.nan
    return q['m10']/q['m00'],q['m01']/q['m00']
def main():
    d=pd.read_csv(OUT/'passages.csv')
    counts=[];motion=[]
    for dt,f in zip(d.date,d.frame):
        z=np.load(CACHE/f'{dt}_{f}.npy')
        x,y=center(z[0]);xx,yy=center(z[-1]);motion.append([dt,f,x,y,xx,yy,xx-x,yy-y,np.hypot(xx-x,yy-y)])
        v=(z>=700)&(z<=2400)
        for band,(lo,hi) in enumerate(zip(edges,edges[1:]),1):
            b=v[:,lo:hi,:].reshape(20,hi-lo,24,8).any((1,3))
            empty=(~b.any(1))
            ends=b.argmax(1)+b[:,::-1].argmax(1)
            inner=(~b).sum(1)-ends-24*empty
            assert inner.min()>=0
            counts.append([band,20,sum(empty),sum(ends>0),sum(inner>0),sum(ends),sum(inner),sum((ends+inner)>0)])
    a=pd.DataFrame(counts,columns='band frames empty any_end any_inner end_bins inner_bins affected'.split()).groupby('band').sum()
    a.to_csv(OUT/'endpoints.csv')
    print(a)
    m=pd.DataFrame(motion,columns='date frame x1 y1 x20 y20 dx dy distance'.split())
    m.to_csv(OUT/'centroid_motion.csv',index=False)
    lst=[]
    for name,g in [('Pooled',m),*list(m.groupby('date'))]:
        lst.append([name,g.distance.count(),g.dx.abs().median(),g.dy.abs().median(),*g.distance.quantile([.25,.50,.75]).values])
    summary=pd.DataFrame(lst,columns='date n abs_x abs_y q1 median q3'.split())
    print(summary)
    summary.to_csv(OUT/'centroid_summary.csv',index=False)
if __name__=='__main__':main()

