from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt,numpy as np
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','ps.fonttype':42})
d=pd.read_csv('editions.csv')
fig,ax=plt.subplots(figsize=(7.1,3.3))
y=np.arange(len(d))
ax.barh(y+.16,100*d.reads,.3,color='#8da5ba',label='Unread share of remaining records')
ax.barh(y-.16,100*d.relative,.3,color='#124e58',label='Saving relative to completion cost')
ax.set_yticks(y,[{'warszawa':'Warsaw','lodz':'Łódź','zabrze':'Zabrze'}[a]+' '+str(b) for a,b in zip(d.city,d.year)])
ax.set_xlim(0,100);ax.set_xlabel('Mean per replay (%)');ax.spines[['right','top']].set_visible(False)
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.42,1.2),ncol=2,fontsize=9)
fig.tight_layout()
for t in ['pdf','eps','png']:fig.savefig('editions.'+t,dpi=400,bbox_inches='tight')
a=pd.read_csv('results.csv').query('tol==.01 & price==100 & ratio==1 & reserve==.5 & cap==.2 & policy=="joint"')
fig,ax=plt.subplots(figsize=(7.1,3.25))
r=np.linspace(1,10,181)
ys=[]
for h in r:
    take=a.forecast.notna() & (a['sample']+100*(2*a.t+a.s)<a.left)
    v=np.where(a.passflag==1,a.full-a.cost,0)-(h-1)*a['sample']
    ys.append([np.where(take,v,0).mean(),np.where(take&(h*a['sample']+100*(2*a.t+a.s)<a.left),v,0).mean()])
for y,c,ls,l in zip(np.array(ys).T,['#904229','#124e58'],['--','-'],['Unchanged plan','Screen again at actual price']):ax.plot(r,y/1000,ls,color=c,label=l,lw=2)
ax.axhline(0,c='k',lw=.7);ax.legend(frameon=False);ax.set_xlabel('Cost of a sampled record / cost of a sequential record');ax.set_ylabel('Mean saving (thousand units)');ax.spines[['right','top']].set_visible(False);ax.set_xlim(1,10)
fig.tight_layout()
for t in ['pdf','eps','png']:fig.savefig('prices.'+t,dpi=400,bbox_inches='tight')
