"""Longer exploratory original-kernel exact core certificates for two remaining
large cases. Add highest omitted violations AND largest full refit support mass
outside core, same original C/p/sigma. No use of test data in core selection."""
import numpy as np,time,json,concurrent.futures,math
from pathlib import Path
from kernel_adaptive_core import KernelCore
from kernel_guarded import KernelGuarded,rbf_grids,assign_minimum,scores
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score

def run(X,C,sigma,limit=65):
 st=time.perf_counter();grids=rbf_grids(X,sigma);D=2*(-np.expm1(-cdist(X,X,'sqeuclidean')/sigma));n=len(X);g=KernelGuarded(X,C,2,sigma,limit=limit,grids=grids);g.warm();ub=g.ub;lb=0.;ix=[];logs=[]
 for j in range(2):
  for i in np.argsort(-g.best[0][j],kind='stable')[:4]:
   if int(i)not in ix:ix.append(int(i))
 while len(ix)<min(n,16):
  a=D[:,ix].min(axis=1);a[ix]=-1;ix.append(int(a.argmax()))
 while time.perf_counter()-st<limit:
  rem=limit-(time.perf_counter()-st)
  if rem<.1:break
  core=np.array(ix,int);gg=(grids[0][np.ix_(core,core)],grids[1][np.ix_(core,core)]);co=KernelCore(X[core],C,2,sigma,limit=rem,constrained=False,grids=gg);r=co.run();lb=max(lb,r['dual']);B=np.array(r['centers']);R=np.array(r['radii']);VD=D[:,core]@B.T-np.einsum('ij,jk,ik->i',B,D[np.ix_(core,core)],B)[None,:]/2-R[None,:]
  if len(B)==2:
   lab=assign_minimum(np.maximum(0,VD),g.kmin)
   for _ in range(12):
    masks=[sum(1<<int(i)for i in np.flatnonzero(lab==j))for j in range(2)];g.update(masks);f=[g.fit(s)for s in masks];BB=np.array([v[2]for v in f]);rr=np.array([v[3]for v in f]);md=D@BB.T-np.einsum('ij,jk,ik->i',BB,D,BB)[None,:]/2-rr[None,:];new=assign_minimum(np.maximum(0,md),g.kmin)
    if np.array_equal(lab,new):break
    lab=new
  ub=g.ub;logs.append(dict(core=list(ix),status=r['status'],lower=r['dual'],full_lower=lb,core_upper=r['primal'],full_upper=ub,elapsed=time.perf_counter()-st))
  if ub-lb<=1e-6*max(1,ub)or len(ix)==n or r['status']=='timelimit':break
  val=VD.min(axis=1);val[ix]=-np.inf;add=[int(i)for i in np.argsort(-val,kind='stable')if i not in ix][:2];
  for j in range(2):
   best=[int(i)for i in np.argsort(-g.best[0][j],kind='stable')if i not in ix and i not in add and g.best[0][j,i]>0]
   if best:add.append(best[0])
  ix.extend(add[:min(4,n-len(ix))])
 return dict(mode='support_core_long',status='interval_target'if ub-lb<=1e-6*max(1,ub)else 'interval_open',primal=ub,dual=lb,gap=(ub-lb)/ub,elapsed=time.perf_counter()-st,iterations=logs,centers=g.best[0].tolist(),radii=g.best[1].tolist(),sigma=sigma,upper_exact_numerator=g.upper_exact.numerator,upper_exact_denominator=g.upper_exact.denominator,minimum_size=g.kmin,beta_witnesses=g.best_witness,assignment_masks=[str(x)for x in g.best[2]])
def one(q):
 f=Path(q['origin']);X=np.load(f).T;t=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1;r=run(X,q['C'],q['sigma'],limit=65);r.update(dataset=q['dataset'],C=q['C'],p=2,n=len(X),origin=str(f),auc=float(roc_auc_score(y,scores(X,T,r))));return r
if __name__=='__main__':
 qs=[q for q in map(json.loads,open('kernel_pilot.jsonl'))if q['dataset']in ['BCWO','segment']]
 with concurrent.futures.ProcessPoolExecutor(max_workers=2)as e:
  for r in e.map(one,qs):
   print(r['dataset'],r['status'],r['gap'],r['elapsed'],flush=True)
   with open('support_core_long_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
