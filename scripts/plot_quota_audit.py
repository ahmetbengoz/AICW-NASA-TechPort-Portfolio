"""Recreate manuscript figures from published aggregate series, including native EPS."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1]
src = base/'analysis/audit'
dest = base/'figures/audit'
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


t=pd.read_csv(src/'warsaw_paths.csv').query('year==2023').set_index('b')*100
f,a=axes()
a.axhline(1,color=grey,ls=(0,(2,2)),lw=1)
a.plot(t.index,t.bound,color=green,label='Best in hindsight',ls='--')
a.plot(t.index,t.test,color=blue,label='Pilot rule on test ballots')
a.plot(t.index,t.validation+t.radius,color=red,label='Validation upper bound')
a.text(51,1.09,'1-point limit',color=grey,fontsize=8.5)
for x,y,dx,dy,col in [(20,t.bound[20],-20,-27,green),(28,t.test[28],7,26,blue),
                      (40,t.validation[40]+t.radius[40],14,18,red)]:
    label(a,x,y,str(x),dx,dy,col)
a.set(xlim=(0,72),ylim=(-.47,3.9),xticks=np.arange(0,73,8),
      yticks=[0,1,2,3],ylabel='Shortfall (percentage points)',xlabel='Review slots transferred between districts')
a.axhline(0,color=grey,lw=.55)
save(f,a,'Figure_1_Warsaw')

n=pd.read_csv(src/'nasa_example.csv')
f,a=axes()
for name,field,col,ls,m,lab in [('recorded','best',grey,':','^','Recorded best'),
                                ('one','best',green,'--','s','Protected best'),
                                ('one','score',blue,'-','o','Protected forest rule')]:
    v=n[n.scenario==name]
    a.plot(v.b,-100*v[field],color=col,ls=ls,marker=m,ms=4,label=lab)
a.axhline(2,color=red,ls=(0,(3,2)),lw=1)
a.text(11.25,2.1,'2-point limit',color=red,fontsize=8.5)
a.annotate('One exposed replacement\nstill costs half a unit',xy=(7,.338),xytext=(7.8,1.15),
    ha='center',fontsize=8.4,arrowprops=dict(arrowstyle='->',color=green,shrinkB=4))
a.set(xlim=(-.2,14.2),ylim=(-.14,3.36),xticks=np.arange(15),yticks=[0,1,2,3],
      ylabel='Shortfall (percentage points)',xlabel='Review slots transferred between programmes')
save(f,a,'Figure_2_TechPort')

