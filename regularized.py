"""Two-channel depth comparator. One early-stopping decision per outer split."""
import numpy as np
import cv2
import torch
from torch import nn
from audit import CACHE,OUT
cv2.setNumThreads(1)
def make_tensor(maps,d):
    m=np.empty_like(maps)
    for i,r in enumerate(d.itertuples()):
        z=np.load(CACHE/f'{r.date}_{r.frame}.npy')
        v=((z>=700)&(z<=2400)).astype('float32')
        m[i]=np.stack([cv2.resize(t,(48,72),interpolation=cv2.INTER_AREA) for t in v])
    return torch.as_tensor(np.stack([maps,m],axis=2),device='cuda' if torch.cuda.is_available() else 'cpu')
def cnn(train,test,x,y,d,sc,design,fold,seed=481):
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    ids=d.animal_id.values
    u=np.random.default_rng(seed).permutation(np.unique(ids[train]))
    hold=np.isin(ids[train],u[:int(np.ceil(.2*len(u)))])
    sub,va=train[~hold],train[hold]
    assert set(ids[train]).isdisjoint(ids[test]) and set(ids[va]).isdisjoint(ids[sub])
    def fit(tr,epochs,valid):
        rng=np.random.default_rng(seed);torch.manual_seed(seed)
        center=y[tr].mean()
        target=torch.tensor(y-center,dtype=torch.float32,device=x.device)
        net=nn.Sequential(nn.Conv2d(2,12,5,stride=2,padding=2),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(12,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(24,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((3,2)),
            nn.Flatten(),nn.Linear(192,32),nn.ReLU(),nn.Dropout(.25),nn.Linear(32,1)).to(x.device)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
        best=np.inf;chosen=0
        for epoch in range(1,epochs+1):
            net.train()
            for batch in np.array_split(rng.permutation(tr),int(np.ceil(len(tr)/32))):
                view=np.array(sc['Five'])[rng.integers(0,5,len(batch))]
                v=x[batch,view]
                if rng.random()<.5:v=v.flip(3)
                a,b=rng.integers(0,7,2)
                v=nn.functional.pad(v,(3,3,3,3))[:,:,a:a+72,b:b+48]
                loss=nn.functional.smooth_l1_loss(net(v).flatten(),target[batch],beta=.2)
                opt.zero_grad();loss.backward();opt.step()
            if valid is not None:
                net.eval()
                with torch.no_grad():
                    z=x[valid][:,sc['Five']]
                    pred=net(z.flatten(0,1)).view(-1,5).mean(1)
                    score=(pred-target[valid]).abs().mean().item()
                if score<best:
                    chosen=epoch;best=score
                if epoch-chosen>=8:break
        return net,center,chosen,best,epoch
    _,_,chosen,score,stop=fit(sub,60,va)
    net,center,_,_,_=fit(train,chosen,None)
    with (OUT/'cnn_training.csv').open('a',encoding='utf8') as fp:
        fp.write(f'{design},{fold},{len(sub)},{len(va)},{len(np.unique(ids[va]))},{chosen},{stop},{score},{len(train)}\n')
    net.eval()
    with torch.no_grad():
        z=torch.cat([net(block.flatten(0,1)).view(-1,20) for block in x[test].split(40)])
        return {'CNN'+k:z[:,ind].mean(1).cpu().numpy()+center for k,ind in sc.items()}
