"""Predeclared optimization panels. All rows, same mathematical kernel model.
A: original author real data, 8 datasets x 4 levels, repetition 2, p2 C=.1.
B: original 5% rep1 p3 C=.1. C: 6 independent ADBench sources, 80 rows
selected without labels by fixed seed; p2 C=.1; deterministic train-only normalisation.
One-thread sequential paired budget, alternated order, no test selection.
Predeclared original largest two datasets in A also compare a fresh padded solver;
no loading of earlier incumbent, no mixing times or selection after seeing rep2.
"""
import os
for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:os.environ[key]="1"
import numpy as np,hashlib,json,time,sys,math
from pathlib import Path
from scipy.spatial.distance import cdist
from kernel_guarded import rbf_grids
from conditional_core_table import CoreTableSolver
from cardinal_core_table import CardinalCore
from kernel_multi_profile import KernelMultiProfile
from kernel_multi_baseline import epigraph_p
from fresh_padded import FreshPadded
NAMES=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
NEW=['12_fault','25_musk','27_PageBlocks','35_SpamBase','36_speech','44_Wilt']
def jobs():
 for level in [.05,.1,.15,.2]:
  for name in NAMES:
   f=next(Path('author_source/RDB/Data_'+name).glob(f'data_train_*_{level}_2.npy'))
   yield dict(panel='A',dataset=name,origin=str(f),p=2,C=.1,rep=2,level=level)
 for name in NAMES:
  f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'))
  yield dict(panel='B',dataset=name,origin=str(f),p=3,C=.1,rep=1,level=.05)
 for name in NEW:
  for rep in [1,2,3]:
   yield dict(panel='C',dataset=name,origin='phase3_public/'+name+'.npz',p=2,C=.1,rep=rep,level=None)
def load_X(j):
 if j['panel']!='C':return np.load(j['origin']).T,None
 X=np.load(j['origin'],allow_pickle=False)['X'].astype(float);ix=np.random.default_rng(20261226+j['rep']).choice(len(X),80,replace=False);X=X[ix];lo=X.min(0);hi=X.max(0);keep=hi>lo;X=(X[:,keep]-lo[keep])*2/(hi-lo)[keep]-1
 if X.shape[1]>64:
  cols=np.argsort(-X.var(axis=0),kind='stable')[:48];X=X[:,cols];j['retained_features']=np.flatnonzero(keep)[cols].tolist()
 else:j['retained_features']=np.flatnonzero(keep).tolist()
 return X,ix.tolist()
def run(j,order,limit=8):
 X,ids=load_X(j);n=len(X);sig=float(np.median(cdist(X,X,'sqeuclidean')));assert X.shape[1]<=64 and sig>0
 st=time.perf_counter();grid=rbf_grids(X,sig);gt=time.perf_counter()-st
 for mode in order:
  if mode=='ours':
   if j['p']==2:r=CoreTableSolver(X,j['C'],2,sig,grids=grid,limit=limit).run()
   else:r=KernelMultiProfile(X,j['C'],j['p'],sig,grids=grid,limit=limit,fast=True).run()
  elif mode=='padded':r=FreshPadded(X,j['C'],2,sig,grids=grid,limit=limit).run()
  else:r=epigraph_p(X,j['C'],sig,grid,p=j['p'],limit=limit)
  r.update(**j,n=n,sigma=sig,seed_indices=ids,search_budget=limit,grid_elapsed=gt,total_elapsed=r['elapsed']+gt,data_sha256=hashlib.sha256(X.astype("<f8").tobytes()).hexdigest(),source_sha256=hashlib.sha256(Path(j['origin']).read_bytes()).hexdigest(),comparison=mode,order=order)
  print(j['panel'],j['dataset'],j['rep'],j['level'],mode,r['status'],(r['primal']-max(0,r['dual']))/r['primal'],r['total_elapsed'],flush=True)
  with open('phase5_panel_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
if __name__=='__main__':
 requested=set(sys.argv[1:] or ['A','B','C']);path=Path('phase5_panel_results.jsonl');done=set()
 def key(r):return (r['panel'],r['dataset'],r['rep'],r['level'],r['comparison'])
 if path.exists():done={key(r)for r in map(json.loads,path.read_text().splitlines())}
 for i,j in enumerate(jobs()):
  if j['panel']not in requested:continue
  order=['ours','scip']if i%2==0 else ['scip','ours']
  if j['panel']=='A' and j['dataset'] in ['BCWO','segment']:order.insert(i%3,'padded')
  order=[m for m in order if key({**j,'comparison':m})not in done]
  if order:run(j,order)
