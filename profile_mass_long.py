"""Predeclared 30-second search extension on five still-open full original RBF
instances; no warm start reuse, exact fixed objective. Parallel runs recorded as
exploratory convergence, not a timing comparison."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import json,time,numpy as np,concurrent.futures
from pathlib import Path
from fast_profile_mass import FastProfileMass
from kernel_guarded import rbf_grids,scores
from sklearn.metrics import roc_auc_score
names=['iris','wine','seeds','BCWO','segment']
def one(q):
 f=Path(q['origin']);X=np.load(f).T;t=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1;st=time.perf_counter();g=rbf_grids(X,q['sigma']);gt=time.perf_counter()-st;r=FastProfileMass(X,q['C'],q['p'],q['sigma'],limit=30,grids=g).run();r.update(dataset=q['dataset'],n=len(X),p=q['p'],C=q['C'],origin=str(f),grid_elapsed=gt,total_elapsed=r['elapsed']+gt,auc=float(roc_auc_score(y,scores(X,T,r))));return r
if __name__=='__main__':
 q=[r for r in map(json.loads,open('kernel_pilot.jsonl'))if r['dataset']in names]
 with concurrent.futures.ProcessPoolExecutor(max_workers=3)as e:
  fs={e.submit(one,r):r for r in q}
  for f in concurrent.futures.as_completed(fs):
   r=f.result();print(r['dataset'],r['status'],r['gap'],r['auc'],r['total_elapsed'],flush=True)
   with open('profile_mass_long_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
