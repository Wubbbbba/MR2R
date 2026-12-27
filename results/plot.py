"""Redraw the three mixed-noise figures from the released measurements."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parent
def read(n):
    with (root/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
groups={r['group']:r for r in read('groups') if r['level']}
data=read('models')
scenes=read('per_image')
blue,red,ink,light='#146491','#ba4b0b','#172e44','#d5e0e8'
P='clipped_psnr_db'
plt.rcParams.update({'font.size':12,'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,
    'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#96aab9','axes.axisbelow':True,
    'axes.formatter.useoffset':False,'legend.frameon':False})
def save(fig,name):
    (root.parent/'figures').mkdir(exist_ok=True)
    fig.savefig(root.parent/'figures'/{'risk':'risk_comparison.png','paired':'paired_psnr_differences.png','tau':'scale_sensitivity.png'}[name],dpi=320)
    plt.close(fig)
for risk in [True,False]:
    fig,axs=plt.subplots(2,3,figsize=(11.4,6.1))
    fig.subplots_adjust(left=.098,right=.982,top=.83,bottom=.134,hspace=.55,wspace=.30)
    for ax,g in zip(axs.T.flat,groups):
        h=groups[g]
        a=sorted((r for r in data if r['group']==g and r['model']!=h['sup']),key=lambda r:float(r['scale']))
        ref=next(r for r in data if r['group']==g and r['model']==h['sup'])
        i=next(i for i,r in enumerate(a) if r['model']==h['chosen'])
        x,q,m,p=[np.array([float(r[k]) for r in a]) for k in ('scale','Q','MSE',P)]
        ax.set_title(g[:2].upper()+'   Level '+h['level'],fontsize=13,loc='left',weight='bold',pad=9)
        ax.set_title(r'$\tau_Q=%.2f$'%x[i],loc='right',fontsize=12,pad=9)
        ax.grid(axis='y',color=light,lw=.8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
        ax.tick_params(length=3,labelsize=11)
        if risk:
            l1,=ax.plot(x,1000*(q-q[i]),'-o',lw=1.85,ms=8.5,mfc='white',mec=blue,mew=1.65,color=blue,label=r'Change in $Q$')
            l2,=ax.plot(x,1000*(m-m[i]),'--o',lw=1.2,ms=3.6,color=red,label='Change in unprojected MSE')
            handles=[l1,l2]
        else:
            l1,=ax.plot(x,p,'-o',lw=1.7,ms=5,color=blue,label='Self-supervised')
            l2=ax.axhline(float(ref[P]),color=ink,ls='--',lw=1.45,label='Supervised')
            l3,=ax.plot(x[i],p[i],'*',ms=16,mec='white',mew=.7,color=red,label=r'Selected by $Q$')
            handles=[l1,l3,l2]
        ax.margins(x=.07,y=.1)
    fig.legend(handles=handles,loc='upper center',ncol=len(handles),bbox_to_anchor=(.52,1.003))
    fig.supylabel(r'Difference from selected scale  ($\times 10^{-3}$)' if risk else 'Mean clipped PSNR (dB)',x=.012,fontsize=13)
    fig.supxlabel(r'Perturbation scale $\tau$',y=.018,fontsize=13)
    save(fig,'risk' if risk else 'tau')
fig,ax=plt.subplots(figsize=(10.5,4.85))
fig.subplots_adjust(left=.095,right=.97,bottom=.21,top=.865)
rng=np.random.default_rng(46)
ax.grid(axis='x',color=light,lw=.8)
ax.axvline(0,color=ink,ls='--',lw=1.2)
labels=[]
for i,(g,h) in enumerate(groups.items()):
    def images(model):
        return {int(r['image']):float(r[P]) for r in scenes if r['group']==g and r['model']==model}
    a,b=images(h['chosen']),images(h['sup'])
    assert sorted(a)==sorted(b)==list(range(801,901))
    vals=np.array([a[k]-b[k] for k in sorted(a)])
    labels.append(g[:2].upper()+' '+h['level'])
    ax.axhline(i,color='#edf1f4',zorder=-1)
    ax.scatter(vals,i+rng.uniform(-.29,.29,len(vals)),color=blue,alpha=.53,s=15,edgecolors='none')
    ax.plot(np.quantile(vals,[.25,.75]),[i]*2,color=ink,linewidth=3.8,solid_capstyle='round')
    ax.plot(vals.mean(),i,marker='D',ms=8,color=red,mec='white',mew=1.1)
ax.set_yticks(range(len(labels)),labels)
ax.set_ylim(len(labels)-.48,-.52)
ax.set_xlabel('Clipped PSNR difference (dB), selected minus supervised',labelpad=7)
fig.legend(handles=[Line2D([],[],lw=0,marker='o',ms=6,color=blue,alpha=.6,label='Image'),
    Line2D([],[],lw=3.8,color=ink,label='Interquartile range'),Line2D([],[],lw=0,marker='D',color=red,label='Mean')],
    loc='upper center',ncol=3)
save(fig,'paired')
