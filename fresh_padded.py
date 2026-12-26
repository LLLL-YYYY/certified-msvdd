"""Fresh, same-budget projected cardinality solver. No earlier solution
replay; common warm start, adaptive lower-core allocation, full feasible refit.
All search and core work charged to the same timer."""
import numpy as np,time,math
from padded_projection import best_core
from kernel_guarded import KernelGuarded,assign_minimum
class FreshPadded:
 def __init__(self,X,C,p,sigma,limit=8,grids=None):
  assert p==2;self.g=KernelGuarded(X,C,p,sigma,limit=limit,grids=grids);self.limit=limit
 def run(self):
  st=time.perf_counter();g=self.g;g.warm();n=g.n;D=g.D;ix=[]
  rank=[np.argsort(-g.best[0][j],kind='stable') for j in range(2)]
  for j in range(min(6,n)):
   for k in range(2):
    i=int(rank[k][j])
    if i not in ix:ix.append(i)
  while len(ix)<min(n,16):
   v=D[:,ix].min(axis=1);v[ix]=-1;ix.append(int(v.argmax()))
  lo=0.;logs=[]
  while time.perf_counter()-st<self.limit:
   rem=self.limit-(time.perf_counter()-st)
   if rem<.05:break
   r=best_core(g,ix.copy(),min(rem,max(.5,self.limit*.28)),g.ub);lo=max(lo,r['dual']);r['cumulative_lower']=lo;r['full_upper']=g.ub;logs.append(r)
   if len(ix)==n and r.get('minimum_leaf_masks'):
    g.update([int(x)for x in r['minimum_leaf_masks']])
   if g.ub-lo<=g.eps or len(ix)==n:break
   cand=[];masks=r.get('minimum_leaf_masks')
   if masks:
    fs=[g.fit(int(s))for s in masks if int(s)];B=np.array([f[2]for f in fs]);R=np.array([f[3]for f in fs]);margin=D@B.T-np.einsum('ij,jk,ik->i',B,D,B)[None,:]/2-R[None,:]
    v=margin.min(axis=1);v[ix]=-np.inf;cand.extend(int(i)for i in np.argsort(-v,kind='stable')if int(i)not in ix)
    if len(fs)==2:
     lab=assign_minimum(np.maximum(0,margin),g.kmin)
     for _ in range(8):
      if time.perf_counter()-st>self.limit:break
      full=[sum(1<<int(i)for i in np.flatnonzero(lab==j))for j in range(2)];g.update(full);f=[g.fit(s)for s in full];B=np.array([x[2]for x in f]);R=np.array([x[3]for x in f]);v=D@B.T-np.einsum('ij,jk,ik->i',B,D,B)[None,:]/2-R[None,:];new=assign_minimum(np.maximum(0,v),g.kmin)
      if np.array_equal(new,lab):break
      lab=new
   added=[]
   for j in range(2):
    i=next((int(i)for i in np.argsort(-g.best[0][j],kind='stable')if i not in ix and i not in added and g.best[0][j,i]>0),None)
    if i is not None:added.append(i)
   ix.extend(added)
   for i in cand:
    if i not in ix:ix.append(i)
    if len(ix)>=len(r['core'])+4:break
   while len(ix)<min(n,len(r['core'])+4):
    a=D[:,ix].min(axis=1);a[ix]=-1;ix.append(int(a.argmax()))
  return dict(mode='fresh_padded_projection',primal=g.ub,dual=lo,gap=(g.ub-lo)/g.ub,status='interval_complete'if g.ub-lo<=g.eps else 'timelimit',elapsed=time.perf_counter()-st,logs=logs,assignment_masks=[str(s)for s in g.best[2]],beta_witnesses=g.best_witness,radii=g.best[1].tolist(),centers=g.best[0].tolist(),upper_exact_numerator=g.upper_exact.numerator,upper_exact_denominator=g.upper_exact.denominator,minimum_size=g.kmin,sigma=g.sigma)
if __name__=='__main__':
 import json
 from kernel_guarded import rbf_grids
 from conditional_core_table import CoreTableSolver
 for q in map(json.loads,open('kernel_pilot.jsonl')):
  if q['dataset']not in ['BCWO','segment']:continue
  X=np.load(q['origin']).T;st=time.perf_counter();grid=rbf_grids(X,q['sigma']);grid_elapsed=time.perf_counter()-st
  for cls in [CoreTableSolver,FreshPadded] if q['dataset']=='BCWO' else [FreshPadded,CoreTableSolver]:
   r=cls(X,q['C'],2,q['sigma'],grids=grid,limit=24).run();r.update(dataset=q['dataset'],n=len(X),origin=q['origin'],C=q['C'],p=2,budget=24,grid_elapsed=grid_elapsed,total_elapsed=r['elapsed']+grid_elapsed)
   print(r['dataset'],r['mode'],r['status'],r['gap'],r['total_elapsed'],flush=True)
   with open('fresh_padded_ablation.jsonl','a')as o:o.write(json.dumps(r)+'\n')
