"""Figures from measured crops and held-out predictions. All axes use the tabulated values."""
from pathlib import Path
import numpy as np
import pandas as pd
from audit import OUT,CACHE,DATES
from features import mask,prof,edges
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
F=OUT.parent/'figures'
F.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':9,'axes.titleweight':'bold',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.labelsize':8,
    'xtick.major.size':3,'ytick.major.size':3,'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False,
    'axes.edgecolor':'#555f66','text.color':'#132534','xtick.color':'#263544','ytick.color':'#263544'})
dark,green,gold,slate='#204e76','#147f79','#b26022','#756593'
names=['6 Dec','20 Feb','20 Mar','27 Mar']
colors=[dark,green,gold,slate]
def save(fig,n):
    for ext,dpi in [('png',600),('svg',450)]:
        fig.savefig(F/f'Fig{n}.{ext}',dpi=dpi,facecolor='white')
    fig.savefig(CACHE/f'Fig{n}_view.png',dpi=145)
    plt.close(fig)
def title(ax,s):ax.set_title(s,loc='left',pad=7)
def plot1():
    fig=plt.figure(figsize=(6.48,4.23))
    grid=fig.add_gridspec(2,1,height_ratios=[1.12,.9],hspace=.56,top=.918,left=.073,right=.975,bottom=.125)
    gs=grid[0].subgridspec(1,3,width_ratios=[1,1,2.7],wspace=.41)
    a,b,c=[fig.add_subplot(k) for k in gs]
    z=np.load(CACHE/'06.12.2024_6.npy')[10]
    fg=mask(z);v=np.where((z>=700)&(z<=2400),z,np.nan)
    cm=mpl.colormaps['viridis_r'].copy();cm.set_bad('#e4e6e9')
    for ax,x,txt in [(a,v,'a   Fixed crop'),(b,np.where(fg,z,np.nan),'b   Mask')]:
        im=ax.imshow(x,cmap=cm,vmin=700,vmax=2400,interpolation='nearest')
        for y in edges[1:-1]:ax.axhline(y-.5,c='white',lw=.75)
        ax.set_xticks([]);ax.set_yticks([]);title(ax,txt)
        for spine in ax.spines.values():spine.set_visible(False)
    for k,(lo,hi) in enumerate(zip(edges,edges[1:])):
        r=prof(v[None,lo:hi])[2][0]
        a.scatter(8*r+3.5,(lo+hi-1)/2,c='white',s=18,edgecolor='#182631',linewidth=.65)
        a.text(-.09,1-(lo+hi)/594,str(k+1),transform=a.transAxes,ha='right',va='center')
    s=pd.read_csv(OUT/'bands.csv')
    left=np.zeros(5)
    for key,col,label in [('foreground',green,'Foreground'),('rest','#899cac','Other return'),('zero','#e0e6eb','Zero')]:
        c.barh(s.band,100*s[key],left=left,color=col,height=.71,label=label)
        left+=100*s[key]
    for h,q in enumerate(s.foreground):c.text(q*50,h+1,f'{q*100:.0f}%',ha='center',va='center',color='white',size=7)
    c.set(ylim=(5.55,.45),yticks=range(1,6),xlim=(0,100),xticks=[0,25,50,75,100],ylabel='Band')
    c.legend(ncol=3,loc='upper center',bbox_to_anchor=(.50,-.138),fontsize=7,columnspacing=1.15,handlelength=1.15,handletextpad=.38)
    title(c,'c   Share of crop pixels (%)')
    gs=grid[1].subgridspec(1,2,wspace=.30)
    d,e=[fig.add_subplot(k) for k in gs]
    t=pd.read_csv(OUT/'by_position.csv')
    for dt,n,color,marker in zip(DATES,names,colors,['o','s','^','D']):
        q=t[t.date==dt]
        for ax,y in [(d,100*q.zero),(e,q.abs_shift)]:
            ax.plot(q.position,y,color=color,lw=1.15,label=n,marker=marker,ms=3,markevery=3)
    title(d,'d   Zero depth (%)');title(e,'e   Absolute ridge offset (pixels)')
    for ax in (d,e):
        ax.set(xlim=(.6,20.4),xticks=[1,5,10,15,20],xlabel='Stored frame position')
        ax.grid(axis='y',color='#e5eaee',lw=.6);ax.set_axisbelow(True)
    d.set(ylim=(13.3,22.1),yticks=[14,16,18,20,22])
    d.legend(loc='center',bbox_to_anchor=(.48,.695),ncol=2,fontsize=7,handlelength=2,columnspacing=1.3,labelspacing=.25,handletextpad=.45)
    save(fig,1)
def plot2():
    fig=plt.figure(figsize=(6.48,3.82))
    gs=fig.add_gridspec(2,1,height_ratios=[.87,1.18],left=.139,right=.975,top=.91,bottom=.144,hspace=.62)
    a=fig.add_subplot(gs[0]);levels=np.arange(2.75,5.01,.25)
    p=pd.read_csv(OUT/'passages.csv')
    s=pd.crosstab(p.date,p.BCS).reindex(index=DATES,columns=levels,fill_value=0)
    d=100*s.div(s.sum(1),axis=0).values
    cm=LinearSegmentedColormap.from_list('teal',['#f0f4f6','#92ccc8','#0f706c','#083e47'])
    a.imshow(d,aspect='auto',cmap=cm,vmin=0,vmax=65,interpolation='nearest')
    for i,j in np.ndindex(d.shape):
        a.text(j,i,str(s.iloc[i,j]) if s.iloc[i,j] else '–',color='white' if d[i,j]>35 else '#122d3b',ha='center',va='center',fontsize=8)
    a.set(yticks=range(4),yticklabels=names,xticks=range(10),xticklabels=[f'{v:.2f}' for v in levels])
    for sp in a.spines.values():sp.set_visible(False)
    a.tick_params(length=0)
    title(a,'a   Passage counts by reference body condition score')
    gg=gs[1].subgridspec(1,4,wspace=.25)
    diff=pd.read_csv(OUT/'simultaneous.csv')
    tests=['CV']+['LODO_'+d for d in DATES]
    for i,(key,name) in enumerate(zip(['Near3','Wide3','Five','All'],['Three central','Three spread','Five spread','All twenty'])):
        ax=fig.add_subplot(gg[i])
        g=diff[diff.model==key].set_index('test').loc[tests]
        ax.axvline(0,c='#83919c',lw=.8,ls='--')
        for j,(_,r) in enumerate(g.iterrows()):
            cc=dark if j==0 else green
            ax.plot([r.lo,r.hi],[j,j],color=cc,lw=1.2)
            ax.scatter(r.delta,j,s=21 if j==0 else 16,marker='D' if j==0 else 'o',color=cc,zorder=3)
        ax.set(ylim=(4.6,-.6),xlim=(-.040,.050),xticks=[-.04,-.02,0,.02,.04],yticks=range(5),yticklabels=['Grouped',*names] if not i else [])
        ax.set_xticklabels(['−.04','−.02','0','.02','.04'],fontsize=7.5)
        ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.axhline(.5,c='#d7dfe4',lw=.7);title(ax,'bcde'[i]+'   '+name)
    fig.text(.55,.027,'Change in MAE from position 11 (BCS points)',ha='center',fontsize=8.5)
    save(fig,2)
def plot3():
    p=pd.read_csv(OUT/'predictions.csv')
    g=p[p.test=='CV'];s=pd.crosstab(g.BCS,g.Conditional)
    fig=plt.figure(figsize=(6.48,3.35))
    gs=fig.add_gridspec(1,2,width_ratios=[1,1.13],left=.097,right=.977,top=.89,bottom=.225,wspace=.29)
    a,b=[fig.add_subplot(k) for k in gs]
    r=np.random.default_rng(481)
    for j,(score,u) in enumerate(g.groupby('BCS')):
        a.scatter(j+r.uniform(-.23,.23,len(u)),u.Five,s=5,color=dark,alpha=.38,edgecolors='none')
        a.plot([j-.31,j+.31],[u.Five.median()]*2,c=gold,lw=1.7,zorder=4)
    a.plot([0,9],[2.75,5],c='#6b7982',ls='--',lw=1)
    a.set(ylabel='Predicted BCS',ylim=(2.65,5.1),yticks=s.index,xlim=(-.55,9.55),xticks=np.arange(10))
    a.set_xticklabels([f'{q:.2f}' for q in s.index],rotation=55,ha='right',fontsize=7.3)
    a.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    title(a,'a   Continuous mean')
    C=s.values
    cm=LinearSegmentedColormap.from_list('teal',['#f3f6f7','#93c6c7','#207775','#10484e'])
    b.imshow(np.log1p(C),cmap=cm,aspect='auto',interpolation='nearest')
    for i,j in np.ndindex(C.shape):
        if C[i,j]:b.text(j,i,str(C[i,j]),ha='center',va='center',color='white' if C[i,j]>=26 else '#143342',fontsize=7.6)
    b.set(yticks=range(len(s)),yticklabels=[f'{q:.2f}' for q in s.index],xticks=range(s.shape[1]))
    b.set_xticklabels([f'{q:.2f}' for q in s.columns],rotation=55,ha='right',fontsize=7.3)
    b.tick_params(length=0);b.set_ylabel('Reference BCS',labelpad=3)
    for sp in b.spines.values():sp.set_visible(False)
    title(b,'b   Conditional median')
    a.set_xlabel('Reference BCS');b.set_xlabel('Predicted BCS')
    save(fig,3)
if __name__=='__main__':plot1();plot2();plot3()



