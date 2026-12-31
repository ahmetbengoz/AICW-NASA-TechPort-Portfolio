from engine import *
import matplotlib.pyplot as plt
import platform,scipy
from scipy.optimize._highspy._core import _Highs
df=pd.read_csv('archive.csv');c=pd.read_csv('certificates.csv');t=pd.read_csv('tight.csv')
assert len(c)==4200 and len(t)==1800
x=df[df.design==0]
assert len(x)==21000
b=pd.read_csv('main.csv')
y=pd.read_csv('year.csv')
q=c[c.start=='constructed']
g=pd.concat([q,t.assign(start='recorded')])
g['solved']=g.gap<=1e-7
g.groupby(['start','policy']).agg({'relative':['mean','median','max'],'solved':'sum'}).to_csv('bounds.csv')
fig,ax=plt.subplots(1,2,figsize=(9,3.25),layout='constrained')
for i,start in enumerate(['constructed','recorded']):
 for z,color in zip(['fixed','scenario','calibrated'],['#02547a','#be5700','#087d5e']):
  a=g[(g.start==start)&(g.policy=='open_'+z)]
  ax[i].plot(np.sort(a.relative)*100,np.arange(1,len(a)+1)/len(a),label=z.capitalize(),color=color,lw=1.8)
 ax[i].set_title(start.capitalize()+' starts')
 ax[i].set_xlabel('Remaining gap (% of upper bound)')
 ax[i].grid(alpha=.2)
ax[0].set_ylabel('Cumulative share of problems')
ax[1].legend(frameon=False,fontsize=8)
fig.savefig('gaps.png',dpi=300)
plt.close()
keys=['city','year','draw','start','policy']
r=x[x.policy.str.startswith('open')].merge(c,on=keys,suffixes=('','_tree'))
r=r.merge(t.assign(start='recorded'),on=keys,how='left',suffixes=('','_tight'))
r['finalgap']=np.where(r.start=='recorded',r.relative_tight,r.relative)
r['seconds_total']=r.plan_s+r.seconds+r.seconds_tight.fillna(0)
fig,ax=plt.subplots(figsize=(6,3.2),layout='constrained')
for z in ['fixed','scenario','calibrated']:
 a=r[r.policy=='open_'+z]
 ax.scatter(a.seconds_total,a.finalgap*100,label=z,s=5,alpha=.45)
ax.legend(frameon=False);ax.set_xlabel('Shared planning + search and tightening (seconds)');ax.set_ylabel('Gap (%)')
fig.savefig('time.png',dpi=220)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stable(p):
 a=pd.read_csv(p)
 return hashlib.sha256(a.drop(columns=[k for k in a if k.endswith('_s') or k in ['rss','seconds','solver_seconds']],errors='ignore').to_csv(index=False,float_format='%.9g').encode()).hexdigest()
files=[Path(k) for k in ['archive.csv','cancellation_results.csv','bounds.csv','year.csv','verification.csv','grid.csv','ineligible.csv','repriced.csv','reprice_summary.csv','avoidable.csv','certificates.csv','tight.csv','stress.csv','exactEB.csv','oracle.csv','main.csv','pairs.csv','legacy/results.csv','legacy/extended.csv','legacy/bridge.csv','supplied/global_results.csv','supplied/restricted_reference_results.csv']]
manifest=dict(analysis_revision=Path('REVISION').read_text().strip() if Path('REVISION').exists() else os.getenv('GIT_COMMIT','see checkout'),inputs=EXPECTED,python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,highs=_Highs().version(),cpu=next(l.strip() for l in open('/proc/cpuinfo') if 'model name' in l),workers=5,blas_threads=1,highs_threads='default',milp_limit=15,nodes_per_search=256,files={str(p):sha(p) for p in files+[Path('inputs.json')]},scientific={str(p):stable(p) for p in files})
Path('RUN_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
