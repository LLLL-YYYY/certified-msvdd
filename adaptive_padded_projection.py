"""Train-only projected lower witness refinement: add omitted violations and
refitted support from the weakest completed core allocation. All old valid
global bounds retained, full feasible UB rechecked. Separate cumulative run."""
import numpy as np,time,json,math
from padded_projection import best_core
from kernel_guarded import KernelGuarded,assign_minimum

def run(q,limit=120):
 X=np.load(q['origin']).T;g=KernelGuarded(X,q['C'],2,q['sigma'],limit=limit);g.warm();n=g.n;D=g.D
 for f in ['scip_kernel_full_results.jsonl','kernel_adaptive_core_results.jsonl','support_core_long_results.jsonl','cardinal_core_results.jsonl','padded_projection_results.jsonl','padded_projection_fast_results.jsonl']:
  try:rec=list(map(json.loads,open(f)))
  except FileNotFoundError:continue
  for r in rec:
   if r.get('dataset')==q['dataset']and 'assignment_masks'in r and r.get('sigma')==q['sigma']:g.update([int(v)for v in r['assignment_masks']])
 st=time.perf_counter();ix=[]
 rank=[np.argsort(-g.best[0][j],kind='stable') for j in range(2)]
 for j in range(5):
  for k in range(2):
   i=int(rank[k][j]);
   if i not in ix:ix.append(i)
 while len(ix)<min(n,16):
  v=D[:,ix].min(axis=1);v[ix]=-1;ix.append(int(v.argmax()))
 lo=0.;logs=[]
 while time.perf_counter()-st<limit:
  rem=limit-(time.perf_counter()-st)
  if rem<.1:break
  r=best_core(g,ix.copy(),min(rem,max(6,limit*.25)),g.ub);lo=max(lo,r['dual']);r['cumulative_lower']=lo;r['full_upper']=g.ub;logs.append(r)
  print(q['dataset'],len(ix),r['status'],r['dual'],(g.ub-lo)/g.ub,r['elapsed'],flush=True)
  if len(ix)==n and r.get('minimum_leaf_masks'):
   g.update([int(x)for x in r['minimum_leaf_masks']])
  if g.ub-lo<=g.eps or len(ix)==n:break
  cand=[];masks=r.get('minimum_leaf_masks')
  if masks:
   fs=[g.fit(int(s))for s in masks if int(s)];B=np.array([f[2]for f in fs]);R=np.array([f[3]for f in fs]);margin=D@B.T-np.einsum('ij,jk,ik->i',B,D,B)[None,:]/2-R[None,:]
   v=margin.min(axis=1);v[ix]=-np.inf;cand.extend(int(i)for i in np.argsort(-v,kind='stable')if int(i)not in ix)
   if len(fs)==2:
    lab=assign_minimum(np.maximum(0,margin),g.kmin)
    for _ in range(10):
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
 return dict(dataset=q['dataset'],n=n,p=2,C=q['C'],sigma=q['sigma'],origin=q['origin'],primal=g.ub,dual=lo,gap=(g.ub-lo)/g.ub,status='interval_target'if g.ub-lo<=g.eps else 'interval_open',elapsed=time.perf_counter()-st,logs=logs,assignment_masks=[str(s)for s in g.best[2]],beta_witnesses=g.best_witness,radii=g.best[1].tolist(),upper_exact_numerator=g.upper_exact.numerator,upper_exact_denominator=g.upper_exact.denominator)
if __name__=='__main__':
 import sys
 for q in map(json.loads,open('kernel_pilot.jsonl')):
  if q['dataset']not in ['BCWO','segment']:continue
  r=run(q,limit=float(sys.argv[1])if len(sys.argv)>1 else 120)
  with open('adaptive_padded_projection_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
