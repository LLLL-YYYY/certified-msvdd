"""Fixed second-stage panel declared before evaluation:
D: original rep1, 5%, p=2, min feasible and max Table5 C (8 x 2).
E: original synthetic rep1, four contamination levels, p=4, C=.1/.2,
paper parameter grid sigma=.25. F: original real rep1 5%, p=4 C=.1,
where n>=40; same median training bandwidth as A. G: repeated original
p3 panel B as a development ablation for generalized profile-free projection.
Same p3 data and parameters, freshly matched three methods. Full faithful model.
Equal 8s search, one-thread sequential, alternating order and common warm policy.
"""
import os
for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:os.environ[key]="1"
import numpy as np,hashlib,json,time,sys
from pathlib import Path
from scipy.spatial.distance import cdist
from kernel_guarded import rbf_grids
from conditional_core_table import CoreTableSolver
from kernel_general_profile import KernelGeneralProfile
from general_padded import GeneralPadded
from kernel_multi_baseline import epigraph_p
NAMES=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
PARAMS={'iris':(.07,.13),'wine':(.07,.13),'seeds':(.07,.13),'glass':(.05,.2),'heart':(.07,.13),'ionosphere':(.05,.5),'BCWO':(.025,.2),'segment':(.025,.5)}
def jobs():
 for name in NAMES:
  f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'))
  for C in PARAMS[name]:yield dict(panel='D',dataset=name,origin=str(f),p=2,C=C,rep=1,level=.05,kernel_scale='median')
 for level in [.05,.1,.15,.2]:
  f=next(Path('author_source/Data').glob(f'data_train_*_{level}_1.npy'))
  for C in [.1,.2]:yield dict(panel='E',dataset='synthetic',origin=str(f),p=4,C=C,rep=1,level=level,kernel_scale=.25)
 for name in NAMES:
  f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'))
  yield dict(panel='F',dataset=name,origin=str(f),p=4,C=.1,rep=1,level=.05,kernel_scale='median')
 for name in NAMES:
  f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'))
  yield dict(panel='G',dataset=name,origin=str(f),p=3,C=.1,rep=1,level=.05,kernel_scale='median')
def key(r):
 return (r['panel'],r['dataset'],r['rep'],r['level'],r['p'],r['C'],r['comparison'])
if __name__=='__main__':
 requested=set(sys.argv[1:]or ['D','E','F','G']);path=Path('phase6_panel_results.jsonl');done=set()
 if path.exists():done={key(r)for r in map(json.loads,path.read_text().splitlines())}
 for i,j in enumerate(jobs()):
  if j['panel']not in requested:continue
  order=['ours','scip']if i%2==0 else ['scip','ours']
  if j['p']>=3:order.insert(i%3,'projection')
  order=[m for m in order if key({**j,'comparison':m})not in done]
  if not order:continue
  X=np.load(j['origin']).T;n=len(X);sig=float(np.median(cdist(X,X,'sqeuclidean')))if j['kernel_scale']=='median'else float(j['kernel_scale'])
  st=time.perf_counter();grid=rbf_grids(X,sig);gt=time.perf_counter()-st
  for mode in order:
   if mode=='ours':
    if j['p']==2:r=CoreTableSolver(X,j['C'],2,sig,grids=grid,limit=8).run()
    else:r=KernelGeneralProfile(X,j['C'],j['p'],sig,grids=grid,limit=8,fast=True).run()
   elif mode=='projection':r=GeneralPadded(X,j['C'],j['p'],sig,grids=grid,limit=8).run()
   else:r=epigraph_p(X,j['C'],sig,grid,p=j['p'],limit=8)
   r.update(**j,n=n,sigma=sig,search_budget=8,grid_elapsed=gt,total_elapsed=r['elapsed']+gt,data_sha256=hashlib.sha256(X.astype('<f8').tobytes()).hexdigest(),source_sha256=hashlib.sha256(Path(j['origin']).read_bytes()).hexdigest(),comparison=mode,order=order)
   print(j['panel'],j['dataset'],j['level'],j['C'],mode,r['status'],(r['primal']-max(0,r['dual']))/max(r['primal'],1e-15),r['total_elapsed'],flush=True)
   with open(path,'a')as o:o.write(json.dumps(r)+'\n')
