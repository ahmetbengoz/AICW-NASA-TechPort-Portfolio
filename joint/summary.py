import pandas as pd,numpy as np
a=pd.read_csv('results.csv')
a['gain']=a.full-a.cost
a['paid']=np.where(a.passflag==1,a['sample'],a.left)
a['saved']=1-a.paid/a.left
a['rel']=a.gain/a.full
a['up']=a.gain>0
a['down']=a.gain<0
a['copy']=(a.areas==0)&(a.passflag==1)
a['direct']=a.forecast.isna()
a['successmix']=a.mixed*a.passflag
a['feas']=a.full_t>=0
a['strong']=a.left-a.cost
a['win']=a.strong>0
b=a.query('tol==.01 & price==100 & ratio==1 & reserve==.5')
v=['passflag','copy','direct','feas','error','mixed','successmix','win','up','down','saved','rel','gain','strong']
def show(df,k,file):
 c=df.groupby(k)[v].agg({i:('sum' if j<10 else 'mean') for j,i in enumerate(v)}).round(4)
 c.to_csv(file+'.csv')
 print(c.to_string())
show(b,['cap','policy'],'bycap')
show(b.query('cap==.2 & policy=="joint"'),['city','year'],'byyear')
show(a.query('policy=="joint" & cap==.2'),['tol','price','ratio','reserve'],'sensitivity')
