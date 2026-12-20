"""Recreate manuscript figures from published aggregate series, including native EPS."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1]
src = base/'analysis/panel'
dest = base/'figures/panel'
dest.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,
    'axes.spines.top':False, 'axes.spines.right':False,'axes.edgecolor':'#515d68',
    'axes.labelcolor':'#152b3c','text.color':'#152b3c','axes.labelpad':6,
    'legend.frameon':False, 'legend.fontsize':8.6,'lines.linewidth':1.9,
    'pdf.fonttype':42,'ps.fonttype':42,'xtick.color':'#273b48','ytick.color':'#273b48'})
blue,red,green,grey='#10558d','#b04016','#007663','#617382'


def axes():
    f,a=plt.subplots(figsize=(6.55,3.18))
    f.subplots_adjust(left=.105,right=.968,top=.834,bottom=.18)
    a.set_axisbelow(True)
    a.grid(axis='y',color='#dbe2e6',lw=.55)
    return f,a


def save(f,a,n):
    a.legend(loc='lower center',bbox_to_anchor=(.5,1.015),borderaxespad=.0,ncol=3,
             columnspacing=1.35,handletextpad=.6,handlelength=2.6)
    for ext in ('eps','pdf','jpg'):
        f.savefig(dest/(n+'.'+ext),facecolor='white',dpi=600,
                  **({'pil_kwargs':{'quality':97,'subsampling':0}} if ext=='jpg' else {}))
    plt.close(f)


def label(a,x,y,text,dx,dy,col):
    a.scatter([x],[y],s=28,c=col,edgecolors='white',linewidths=.6,zorder=6)
    a.annotate(text,(x,y),xytext=(dx,dy),textcoords='offset points',
               ha='center',color=col,fontsize=9,fontweight='bold',
               arrowprops=dict(arrowstyle='-',color=col,lw=.8,shrinkB=4))


t=pd.read_csv(src/'paths.csv').query("edition==2023").set_index('b')
f,a=axes()
a.axhline(1,color=grey,ls=(0,(2,2)),lw=1)
a.axvline(24,color=grey,ls=(0,(5,3)),lw=1)
a.text(23.6,2.13,'Cap: 24',ha='right',color=grey,fontsize=8.5)
a.plot(t.index,100*t.best,color=green,label='Best feasible list',ls='--')
a.plot(t.index,100*t.full,color=blue,label='Pilot ranking')
a.plot(t.index,100*t.fixed_upper,color=red,label='Validation check',ls='-.')
a.text(38,1.045,'Limit: 1 point',color=grey,fontsize=8.5)
for x,y,dx,dy,col in [(22,t.best[22],-12,-28,green),(29,t.full[29],8,25,blue),
                      (33,t.fixed_upper[33],14,17,red)]:
    label(a,x,100*y,str(x),dx,dy,col)
a.set(xlim=(12,46),ylim=(.0,2.38),xticks=[12,16,20,24,28,32,36,40,44],
      yticks=[0,.5,1,1.5,2],ylabel='Shortfall (percentage points)',xlabel='Transfers between areas')
save(f,a,'Figure_1_Example')

d=pd.read_csv(src/'decisions.csv')
c=d.groupby(['cap_pct','verdict']).n.sum().unstack().fillna(0)/8
f,a=axes()
x=np.arange(len(c))
bt=np.zeros(len(c))
for key,lab,col in [('support','Supported',green),('open','Unresolved','#d9e1eb'),('exclude','Ranking ruled out',blue)]:
    v=c[key].values
    a.bar(x,v,bottom=bt,color=col,width=.74,label=lab)
    for i,r in enumerate(v):
        if r>=5:
            a.text(i,bt[i]+r/2,str(round(r*8)),fontsize=8.1,ha='center',va='center',
                    color='#132737' if key=='open' else 'white')
    bt+=v
a.set(xticks=x,xticklabels=[f'{z}%' for z in c.index],ylim=(0,100),yticks=[0,25,50,75,100],
      ylabel='Share of replays (%)',xlabel='Transfer cap as a percentage of review slots')
save(f,a,'Figure_2_Verdicts')
