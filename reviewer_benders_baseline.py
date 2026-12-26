"""Independent full-size cutting-plane reference for the same kernel objective.
MILP lower relaxation with valid capped dual subset cuts (not the proposed
conditional-capacity search). At an integer partition, solve the separate
group QPs to propose witnesses, evaluate them on outward grids, and add a
linear cut valid for every membership choice; retain a checked feasible upper.
SCIP master numerical bounds are not rigorous certificates. No proprietary
solver license needed. Includes every original full training point.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import math,time,json,hashlib,numpy as np
from pathlib import Path
from fractions import Fraction as Fr
from scipy.spatial.distance import cdist
from pyscipopt import Model,quicksum
from guarded import G,Q,down,up
from kernel_guarded import KernelGuarded,rbf_grids
from conditional_core_table import CoreTableSolver

def cut_coeff(D,ix,z):
 # For any S, the restricted weights are feasible with total mass <= 1.
 # q - sum_i incident_i*(1-z_i) <= sum_{i<h in S} w_i*w_h*Dlo_ih
 # (each excluded interaction is removed at least once).
 assert len(ix)==len(z)and int(z.sum())<=Q and np.all(z>=0)
 nz=[(int(i),int(w))for i,w in zip(ix,z)if w]
 denom=Q*Q*G
 incident={i:0 for i,w in nz};q=0
 for k,(i,w)in enumerate(nz):
  for h,v in nz[:k]:
   t=w*v*int(D[i,h]);q+=t;incident[i]+=t;incident[h]+=t
 return max(0.,down(Fr(q,denom))),{i:up(Fr(v,denom))for i,v in incident.items()}

def solve(X,C,sig,grid,limit=8):
 start=time.perf_counter();n=len(X);p=2;k=math.ceil(1/Fr(str(C)));g=KernelGuarded(X,C,p,sig,grids=grid);g.warm();initial=g.ub
 m=Model('independent_msvdd_cutting_planes');m.hideOutput();m.setIntParam('parallel/maxnthreads',1);m.setRealParam('limits/gap',1e-7);m.setRealParam('numerics/feastol',1e-8)
 z=[[m.addVar(vtype='B')for i in range(n)]for j in range(p)]
 t=[m.addVar(lb=0.)for j in range(p)]
 for i in range(n):m.addCons(quicksum(z[j][i]for j in range(p))==1)
 for j in range(p):m.addCons(quicksum(z[j])>=k)
 m.addCons(z[0][0]==1) # equivalent label symmetry
 m.setObjective(quicksum(t),'minimize');seen=set();cuts=0
 def add(ix,w):
  nonlocal cuts
  q,inc=cut_coeff(grid[0],ix,w);tag=tuple((i,int(b))for i,b in zip(ix,w)if b)
  if q<=0 or tag in seen:return 0
  seen.add(tag)
  for j in range(p):m.addCons(t[j]>=q-quicksum(v*(1-z[j][i])for i,v in inc.items()))
  cuts+=p;return p
 def use_mask(mask):
  fit=g.fit(mask);ix=fit[4];w,_=g.witness[tuple(ix)];return add(ix,w)
 for mask in g.best[2]:use_mask(mask)
 # Seed valid pair witnesses for the eight farthest neighbors per row.
 pairs=set()
 for i in range(n):
  for h in np.argsort(-grid[0][i],kind='stable')[:min(8,n-1)]:
   if i!=h:pairs.add(tuple(sorted((i,int(h)))))
 # Exact normalized pair bound uses total mass= min(2C,1).
 # If both points assigned, f(S)>=f({i,h}); when not, RHS<=0.
 w=min(Fr(str(C)),Fr(1,2))
 for i,h in sorted(pairs):
  val=max(0.,down(w*Fr(int(grid[0][i,h]),2*G)))
  for j in range(p):m.addCons(t[j]>=val*(z[j][i]+z[j][h]-1))
  cuts+=p
 # More powerful seeded witness cuts: far-spread subsets from each of four
 # deterministic k-means warm starts obtained from the candidate's initial fit.
 for mask in g.best[2]:
  ids=np.array([i for i in range(n)if (mask>>i)&1])
  if len(ids)>=k:
   for i in ids[:min(4,len(ids))]:
    order=ids[np.argsort(-grid[0][i,ids],kind='stable')[:k]]
    use_mask(sum(1<<int(h)for h in order))
 search_start=time.perf_counter();lb=0.;iterations=0;status='timelimit';nodes=0
 while time.perf_counter()-search_start<limit:
  remain=limit-(time.perf_counter()-search_start)
  if remain<=0:break
  m.setRealParam('limits/time',remain);m.optimize();iterations+=1;nodes+=int(m.getNNodes())
  cur=float(m.getDualbound())
  if math.isfinite(cur)and cur<1e19:lb=max(lb,max(0.,cur))
  st=str(m.getStatus())
  if not m.getNSols():status=st;break
  sol=m.getBestSol();masks=[sum(1<<i for i in range(n)if m.getSolVal(sol,z[j][i])>.5)for j in range(p)]
  assert len(masks)==p and min(s.bit_count()for s in masks)>=k and (masks[0]&masks[1])==0
  g.update(masks)
  if lb>=g.ub-1e-7:status='numerical_gap_met';break
  if st!='optimal':status=st;break
  m.freeTransform()
  added=sum(use_mask(mask)for mask in masks)
  if not added:status='cut_stagnation';break
 bounds=dict(dual=lb,primal=g.ub,gap=(g.ub-min(lb,g.ub))/max(1e-12,g.ub),status=status,iterations=iterations,cuts=cuts,nodes=nodes,elapsed=time.perf_counter()-start,search_elapsed=time.perf_counter()-search_start,build_elapsed=search_start-start,warm=initial,centers=g.best[0].tolist(),radii=g.best[1].tolist(),sigma=sig,assignment_masks=[str(x)for x in g.best[2]],beta_witnesses=g.best_witness,upper_exact_numerator=g.upper_exact.numerator,upper_exact_denominator=g.upper_exact.denominator)
 return bounds

if __name__=='__main__':
 import sys
 NAMES=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
 path=Path('reviewer_benders_results.jsonl')
 done={(r['dataset'],r['comparison'])for r in map(json.loads,path.read_text().splitlines())}if path.exists()else set()
 for i,name in enumerate(NAMES):
  if len(sys.argv)>1 and name not in sys.argv[1:]:continue
  f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'));X=np.load(f).T;sig=float(np.median(cdist(X,X,'sqeuclidean')))
  st=time.perf_counter();grid=rbf_grids(X,sig);gt=time.perf_counter()-st
  order=['candidate','benders']if i%2==0 else ['benders','candidate']
  for mode in order:
   if (name,mode)in done:continue
   r=CoreTableSolver(X,.1,2,sig,grids=grid,limit=8).run()if mode=='candidate' else solve(X,.1,sig,grid,limit=8)
   r.update(dataset=name,p=2,C=.1,origin=str(f),rep=1,level=.05,n=len(X),data_sha256=hashlib.sha256(X.astype('<f8').tobytes()).hexdigest(),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),comparison=mode,search_budget=8,total_elapsed=r['elapsed']+gt,grid_elapsed=gt,order=order)
   with path.open('a')as o:o.write(json.dumps(r)+'\n')
   print(name,mode,r['status'],r['dual'],r['primal'],r['total_elapsed'],flush=True)
