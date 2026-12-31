import subprocess as sp,sys,os,platform,hashlib,json
from pathlib import Path
import numpy,pandas,scipy
from scipy.optimize._highspy._core import _Highs
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
if __name__=='__main__':
 import shutil
 if not Path("legacy").exists():
  Path("legacy").mkdir()
  for f in Path("..").glob("*.py"):shutil.copy(f,"legacy")
 mode=sys.argv[1];assert mode in ['smoke','full']
 paths=sys.argv[2:];assert paths
 def run(*args):sp.run([sys.executable,*args],check=True)
 sp.run(['g++','-std=c++17','-O3','-fPIC','-shared','sweep.cpp','-o','sweep.so'],check=True)
 run('tests.py');run('cancellation_check.py');run('oracle.py',*paths);run('stress.py');run('engine.py','smoke',*paths)
 if mode=='full':
  run('reproduce.py',*paths)
  run('engine.py','archive',*paths)
  run('reprice.py',*paths);run('report.py');run('avoidable.py');run('certify.py',*paths);run('tighten.py',*paths)
  run('tables.py')
