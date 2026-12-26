"""Prespecified reviewer robustness panel: eight original sources at 5%,
p=2 (second rep; panel A), p=3/4 (first rep; B/F).
New sequential fresh proposed 8s and strengthened reference 24s plus
transfer of the proposed incumbent. All 24 retained. Comparison deliberately
favors reference; not described as equal work. Compare both common-incumbent
gaps and native gaps. No held-out labels. Old results untouched.
"""
import os
for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:os.environ[k]="1"
import json,time,hashlib,math,sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from kernel_guarded import rbf_grids
from conditional_core_table import CoreTableSolver
from kernel_multi_profile import KernelMultiProfile
from kernel_general_profile import KernelGeneralProfile
from reviewer_conic_stress import epigraph_stress
NAMES=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
out=Path('reviewer_stress_panel.jsonl')
done={(r['p'],r['dataset'],r['comparison']):r for r in map(json.loads,out.read_text().splitlines())} if out.exists() else {}
def save(r):
 with out.open('a') as o:o.write(json.dumps(r)+'\n')
 print(r['dataset'],r['p'],r['comparison'],r['status'],r['dual'],r['primal'],r['total_elapsed'],flush=True)
for P in [2,3,4]:
 for name in NAMES:
  if len(sys.argv)==3 and (P!=int(sys.argv[1]) or name!=sys.argv[2]):continue
  rep=2 if P==2 else 1
  f=next(Path('author_source/RDB/Data_'+name).glob(f'data_train_*_0.05_{rep}.npy'))
  if (P,name,'scip_stress') in done:continue
  X=np.load(f).T;C=.1;sig=float(np.median(cdist(X,X,'sqeuclidean')))
  st=time.perf_counter();grid=rbf_grids(X,sig);gt=time.perf_counter()-st
  base=dict(dataset=name,p=P,C=C,rep=rep,level=.05,origin=str(f),n=len(X),sigma=sig,grid_elapsed=gt,data_sha256=hashlib.sha256(X.astype('<f8').tobytes()).hexdigest(),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
  r=done.get((P,name,'ours'))
  if r is None:
   cls={2:CoreTableSolver,3:KernelMultiProfile,4:KernelGeneralProfile}[P]
   kw={'fast':True} if P>2 else {}
   r=cls(X,C,P,sig,grids=grid,limit=8,**kw).run()
   r.update(**base,comparison='ours',search_budget=8,total_elapsed=r['elapsed']+gt);save(r)
  assert r['data_sha256']==base['data_sha256'] and r['source_sha256']==base['source_sha256']
  s=epigraph_stress(X,C,sig,grid,r,p=P,limit=24)
  s.update(**base,comparison='scip_stress',search_budget=24,total_elapsed=s['elapsed']+gt);save(s)
