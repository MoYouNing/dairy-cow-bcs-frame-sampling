"""Match the four sessions to files, record all exclusions, verify and cache the crops."""
from pathlib import Path
import argparse, os, re, hashlib
from concurrent.futures import ThreadPoolExecutor
import cv2
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent/'results'
CACHE=OUT.parent/'cache'
DATES=['06.12.2024','20.02.2025','20.03.2025','27.03.2025']
def stamp(p):
    h,m,s,ms=map(int,Path(p).stem.split('.'))
    return ((h*60+m)*60+s)*1000+ms
def index(root):
    files={}
    for base,_,names in os.walk(root):
        rel=Path(base).relative_to(root).parts
        if len(rel)<3 or rel[-1].lower() not in ['depth','rgb'] or not rel[-2].isdigit():continue
        dt=rel[0][:10]
        if dt not in DATES:continue
        for f in names:
            if not f.lower().endswith('.png'):continue
            key=(dt,int(rel[-2]),rel[-1].lower(),f)
            if key in files:raise ValueError((key,files[key],base))
            files[key]=Path(base)/f
    return files
def run(root):
    OUT.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
    d=pd.read_excel(root/'Dataset.xlsx')
    files=index(root)
    print('Files in image folders',len(files),flush=True)
    sets=set()
    groups=[]
    for (dt,f),g in d.groupby(['data','frame']):
        keys=[]
        for k,field in [('depth','depth_path'),('rgb','RGB_path')]:
            a=sorted({(dt,f,k,re.split(r'[\\/]',p)[-1]) for p in g[field]},key=lambda x:stamp(x[-1]))
            keys.append(a);sets.update(a)
        groups.append((dt,f,g,keys))
    for cat,items in [('unindexed',set(files)-sets),('unmatched',sets-set(files))]:
        pd.DataFrame(sorted(items),columns=['session','folder','modality','file']).to_csv(OUT/(cat+'.csv'),index=False)
        print(cat,len(items),sorted(items)[:3],flush=True)
    def check(arg):
        dt,f,g,(deps,rgbs)=arg
        r=dict(date=dt,frame=f,rows=len(g),animal_id='|'.join(map(str,sorted(g.animal_id.unique()))),BCS='|'.join(map(str,sorted(g.BCS.unique()))))
        r.update(depth=sum(k in files for k in deps),rgb=sum(k in files for k in rgbs),matched_times=sum(a[-1]==b[-1] for a,b in zip(deps,rgbs)))
        issues=[]
        if g.animal_id.nunique()!=1 or g.BCS.nunique()!=1:issues.append('conflicting animal ID or BCS')
        if r['depth']!=20:issues.append('incomplete depth')
        missing=[];crops=[]; times=[]; rec=[]
        for i,k in enumerate(deps):
            if k not in files:continue
            p=files[k]
            im=cv2.imdecode(np.frombuffer(p.read_bytes(),dtype=np.uint8),-1)
            if im is None or im.shape!=(424,512) or im.dtype!=np.uint16:
                issues.append('depth decode or format error'); continue
            times.append(stamp(p.name))
            crops.append(im[85:382,160:352].copy())
            rec.append([dt,f,i+1,p.name,times[-1],hashlib.sha256(im.tobytes()).hexdigest()])
        r['decoded']=len(crops)
        r['status']=' + '.join(issues) or 'included'
        if len(crops)==20:
            np.save(CACHE/f'{dt}_{f}.npy',np.stack(crops))
            r['min_gap']=min(np.diff(times)); r['span']=times[-1]-times[0]
        return r,rec
    audit=[]; metadata=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,(r,rec) in enumerate(pool.map(check,groups)):
            audit.append(r);metadata.extend(rec)
            if i%100==0:print(i,r,flush=True)
    a=pd.DataFrame(audit)
    a.to_csv(OUT/'audit.csv',index=False)
    b=pd.DataFrame(metadata,columns=['date','frame','position','filename','ms','depth_sha256'])
    b.to_csv(OUT/'timestamps.csv',index=False)
    print(a.groupby(['date','status']).agg(dict(rows='sum',frame='size',depth='sum',rgb='sum',matched_times='sum',decoded='sum',min_gap='min',span='median')))
    print('duplicate maps',b.depth_sha256.duplicated().sum())
    s=a.loc[a.status=='included',['date','frame','animal_id','BCS']].astype({'animal_id':int,'BCS':float})
    s.to_csv(OUT/'passages.csv',index=False)
    print('animals',s.animal_id.nunique(),s.animal_id.value_counts().value_counts());print(s.groupby('date').BCS.describe())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)

