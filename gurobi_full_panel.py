"""Full-size original kernel model vs licensed Gurobi; no sample reduction.
Run only on a computer whose installed Gurobi license permits this model.
Default: original first repetition, 5% contamination, p=2,C=.1 and identical
median squared-distance RBF scale with one thread, 8 search seconds.
The exact same method is used in the previous small-scale Gurobi controls.
The script stops on license limitation; no alternative solver substitution.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import time,json,hashlib,numpy as np
from scipy.spatial.distance import cdist
from kernel_guarded import rbf_grids
from conditional_core_table import CoreTableSolver
from gurobi_strict_small import solve
import gurobipy as gp
NAMES=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
OUT=Path('gurobi_full_matched_results.jsonl')
done={(r['dataset'],r['comparison']):r for r in map(json.loads,OUT.read_text().splitlines())}if OUT.exists()else {}
for i,name in enumerate(NAMES):
 f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'));X=np.load(f).T
 sig=float(np.median(cdist(X,X,'sqeuclidean')));st=time.perf_counter();grid=rbf_grids(X,sig);gt=time.perf_counter()-st
 base=dict(dataset=name,n=len(X),p=2,C=.1,rep=1,level=.05,sigma=sig,grid_elapsed=gt,search_budget=8,origin=str(f),data_sha256=hashlib.sha256(X.astype('<f8').tobytes()).hexdigest(),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),gurobi_version=list(gp.gurobi.version()))
 order=['ours','direct','shared'];order=order[i%3:]+order[:i%3]
 for mode in order:
  if (name,mode)in done:continue
  try:
   r=CoreTableSolver(X,.1,2,sig,grids=grid,limit=8).run()if mode=='ours' else solve(X,.1,sig,grid,mode=='shared',limit=8)
  except gp.GurobiError as e:
   with open('gurobi_full_matched_errors.jsonl','a')as o:o.write(json.dumps({**base,'comparison':mode,'error_number':e.errno,'error':str(e)})+'\n')
   raise SystemExit("Full-size evaluation stopped: "+str(e))
  r.update(**base,comparison=mode,total_elapsed=r['elapsed']+gt,order=order)
  with OUT.open('a')as o:o.write(json.dumps(r)+'\n')
  print(name,mode,r['status'],r.get('primal'),r.get('dual'),flush=True)
