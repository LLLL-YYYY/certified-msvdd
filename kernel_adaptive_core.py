"""Relaxed kernel cores give valid lower bounds (dropping full minimum sizes),
full upper reassigns and refits with exact minimum-capacity witnesses; uses original
RBF kernel and fixed sigma/C throughout. Small core solve via profile mass."""
import time,json,numpy as np,math,concurrent.futures,os
from pathlib import Path
from profile_mass_linear import ProfileLinear
from kernel_guarded import KernelGuarded,rbf_grids,assign_minimum,scores
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
class KernelCore(KernelGuarded):
 # The general linear-profile engine operates on pair distances and soft-ball
 # witnesses; overridden kernel fit/update keep the true Hilbert-space objective.
 mass=True;fast=True
 run=ProfileLinear.run

def run(X,C,sigma,limit=30,initial=12,batch=4):
 st=time.perf_counter();grids=rbf_grids(X,sigma);gt=time.perf_counter()-st;D=2*(-np.expm1(-cdist(X,X,'sqeuclidean')/sigma));n=len(X);g=KernelGuarded(X,C,2,sigma,limit=limit,grids=grids);g.warm();ub=g.ub;lb=0.;logs=[];# initialize mixed support/farthest candidates, fixed rule
 ix=[];beta=g.best[0]
 for j in range(2):
  for i in np.argsort(-beta[j],kind='stable')[:initial//4]:
   if int(i)not in ix:ix.append(int(i))
 if not ix:ix=[int(D.max(axis=1).argmax())]
 while len(ix)<min(initial,n):
  a=D[:,ix].min(axis=1);a[ix]=-1;ix.append(int(a.argmax()))
 while time.perf_counter()-st<limit:
  rem=limit-(time.perf_counter()-st)
  if rem<.1:break
  core=np.array(ix,int);gg=(grids[0][np.ix_(core,core)],grids[1][np.ix_(core,core)]);co=KernelCore(X[core],C,2,sigma,limit=rem,constrained=False,grids=gg);r=co.run();lb=max(lb,r['dual']);B=np.array(r['centers']);R=np.array(r['radii']);VD=D[:,core]@B.T-np.einsum('ij,jk,ik->i',B,D[np.ix_(core,core)],B)[None,:]/2-R[None,:]
  if len(B)==2:
   lab=assign_minimum(np.maximum(0,VD),g.kmin)
   for _ in range(10):
    masks=[sum(1<<int(i)for i in np.flatnonzero(lab==j))for j in range(2)];g.update(masks);f=[g.fit(s)for s in masks];BB=np.array([u[2]for u in f]);rr=np.array([u[3]for u in f]);md=D@BB.T-np.einsum('ij,jk,ik->i',BB,D,BB)[None,:]/2-rr[None,:];new=assign_minimum(np.maximum(0,md),g.kmin)
    if np.array_equal(new,lab):break
    lab=new
  ub=g.ub;logs.append(dict(core=list(ix),status=r['status'],lower=r['dual'],full_lower=lb,core_upper=r['primal'],full_upper=ub,elapsed=time.perf_counter()-st))
  if ub-lb<=1e-6*max(1,ub)or len(ix)==n or r['status']=='timelimit':break
  val=VD.min(axis=1);val[ix]=-np.inf;order=np.argsort(-val,kind='stable');ix.extend([int(i)for i in order if i not in ix][:min(batch,n-len(ix))])
 return dict(mode='kernel_adaptive_core',primal=ub,dual=lb,gap=(ub-lb)/max(ub,1e-12),status='interval_target'if ub-lb<=1e-6*max(1,ub)else 'interval_open',elapsed=time.perf_counter()-st,grid_elapsed=gt,iterations=logs,centers=g.best[0].tolist(),radii=g.best[1].tolist(),sigma=sigma,upper_exact_numerator=g.upper_exact.numerator,upper_exact_denominator=g.upper_exact.denominator,minimum_size=g.kmin,beta_witnesses=g.best_witness,assignment_masks=[str(v)for v in g.best[2]])
def one(q):
 f=Path(q['origin']);X=np.load(f).T;t=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1;r=run(X,q['C'],q['sigma'],limit=24);r.update(dataset=q['dataset'],C=q['C'],n=len(X),p=2,origin=str(f),auc=float(roc_auc_score(y,scores(X,T,r))));return r
if __name__=='__main__':
 jobs=[q for q in map(json.loads,open('kernel_pilot.jsonl'))if q['dataset']in ['iris','BCWO','segment']]
 with concurrent.futures.ProcessPoolExecutor(max_workers=3)as e:
  fs={e.submit(one,q):q for q in jobs}
  for f in concurrent.futures.as_completed(fs):
   try:r=f.result()
   except Exception as err:r=dict(dataset=fs[f]['dataset'],error=repr(err))
   print(r.get('dataset'),r.get('status'),r.get('gap'),r.get('error'),flush=True)
   with open('kernel_adaptive_core_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
