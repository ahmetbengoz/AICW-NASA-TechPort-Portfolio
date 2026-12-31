import subprocess as sp,sys,os,hashlib
from pathlib import Path
data=[str(Path(p).resolve()) for p in sys.argv[1:]]
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
for root,steps in [('supplied',['boundary_check','global_check','restricted_reference_check']),('legacy','run verify summary guard frontier extend compare bridge assess prune boundary plots'.split())]:
 for name in steps:
  args=data if name in ['run','extend','bridge','prune','compare'] else []
  print(root,name,flush=True)
  with open(root+'/'+name+'.log','w') as w:sp.run([sys.executable,name+'.py',*args],cwd=root,stdout=w,check=True)
