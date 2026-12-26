"""Same-machine open solver comparator for original RBF model, full author splits.
Numerical eigenspace factorization of PSD K, verify reconstruction; alpha<=C*z,
alpha sums one, exactly p nonempty. Safe distance big-M. Shared deterministic
warm feasible candidate supplied to SCIP. Report float numerical solver's gap,
not a rigorous certificate; our integer bounds are independent."""
import time,json,numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist
from kernel_guarded import KernelGuarded,rbf_grids
from conditional_core_table import CoreTableSolver
from pyscipopt import Model,quicksum

def epigraph_stress(X,C,sigma,grids,incumbent,p=3,limit=24):
 st=time.perf_counter();n=len(X);K=np.exp(-cdist(X,X,'sqeuclidean')/sigma);l,U=np.linalg.eigh(K);A=U*np.sqrt(np.maximum(l,0));err=float(np.max(np.abs(A@A.T-K)));assert err<1e-10
 # Shared warm start, no evaluation data.
 print("STRESS_STAGE reference warm start",flush=True);g=KernelGuarded(X,C,p,sigma,grids=grids,limit=limit);g.warm();print("STRESS_STAGE warm complete",flush=True);B,R=g.best[:2];z=np.array([[int(s)>>i&1 for i in range(n)]for s in g.best[2]]);o=R.argsort();B=B[o];R=R[o];z=z[o];center=B@A;dd=cdist(A,center,'sqeuclidean').T;xi=np.maximum(0,(z*(dd-R[:,None])).sum(axis=0));warm=float(R.sum()+C*xi.sum())
 print('STRESS_STAGE model build',flush=True);m=Model('kernel_misoco_epigraph');m.hideOutput();m.setIntParam('parallel/maxnthreads',1);m.setRealParam('limits/gap',1e-6);m.setRealParam('numerics/feastol',1e-8)
 rr=[m.addVar(lb=0.)for j in range(p)];xx=[m.addVar(lb=0.)for i in range(n)];zz=[[m.addVar(vtype='B')for i in range(n)]for j in range(p)];a=[[m.addVar(lb=0.,ub=C)for i in range(n)]for j in range(p)]
 # Drop only exact numerical zero feature columns (factor identity remains verified).
 lo=A.min(axis=0);hi=A.max(axis=0);c=[[m.addVar(lb=float(lo[k]),ub=float(hi[k]))for k in range(n)]for j in range(p)]
 t=[m.addVar(lb=0.,ub=1.+4*err+1e-8) for j in range(p)]
 for i in range(n):m.addCons(quicksum(zz[j][i]for j in range(p))==1)
 for j in range(p):
  m.addCons(quicksum(a[j])==1)
  for k in range(n):m.addCons(c[j][k]==quicksum(float(A[i,k])*a[j][i]for i in range(n)if A[i,k]!=0.))
  m.addCons(quicksum(c[j][k]*c[j][k] for k in range(n))<=t[j])
  for i in range(n):
   m.addCons(a[j][i]<=C*zz[j][i]);dist=float(A[i]@A[i])-2*quicksum(float(A[i,k])*c[j][k] for k in range(n))+t[j];m.addCons(dist<=rr[j]+xx[i]+(2.+4*err+1e-9)*(1-zz[j][i]))
 
 # Independent geometric strengthening, no proposed conditional-mass bounds:
 # |S_j| >= ceil(1/C). For i,h in the same group, the parallelogram
 # inequality implies D_ih <= 4 R_j + 2 xi_i + 2 xi_h.
 # Lower-enclosed distance is used; when either is absent RHS is
 # automatically nonnegative. The fixed top-eight farthest neighbors
 # of every row limit model size, with deterministic tie ordering.
 import math
 from fractions import Fraction
 from guarded import G
 kmin=math.ceil(1/Fraction(str(C)));pairs=set()
 for i in range(n):
  for h in np.argsort(-grids[0][i],kind='stable')[:min(8,n-1)]:
   if i!=h:pairs.add(tuple(sorted((i,int(h)))))
 for j in range(p):
  m.addCons(quicksum(zz[j])>=kmin)
  for i,h in sorted(pairs):
   d=float(grids[0][i,h])/G
   m.addCons(4*rr[j]+2*xx[i]+2*xx[h]>=d*(zz[j][i]+zz[j][h]-1))
 for j in range(p-1):m.addCons(rr[j]<=rr[j+1])
 m.setObjective(quicksum(rr)+C*quicksum(xx),'minimize')
 sol=m.createSol()
 for j in range(p):
  m.setSolVal(sol,rr[j],float(R[j]));m.setSolVal(sol,t[j],float(center[j]@center[j]));
  for i in range(n):m.setSolVal(sol,a[j][i],float(B[j,i]));m.setSolVal(sol,zz[j][i],float(z[j,i]));m.setSolVal(sol,c[j][i],float(center[j,i]))
 for i in range(n):m.setSolVal(sol,xx[i],float(xi[i]+1e-9))
 admitted=m.addSol(sol,free=True)
 # Provide the proposed algorithm's independently feasible incumbent as
 # an extra advantage to the reference (not a cold/equal-work benchmark).
 B=np.array(incumbent['centers']);R=np.array(incumbent['radii'])
 z=np.array([[int(mask)>>i&1 for i in range(n)]for mask in incumbent['assignment_masks']])
 o=R.argsort();B=B[o];R=R[o];z=z[o];center=B@A;dd=cdist(A,center,'sqeuclidean').T
 xi=np.maximum(0,(z*(dd-R[:,None])).sum(axis=0))
 transferred_value=float(R.sum()+C*xi.sum())
 sol=m.createSol()
 for j in range(p):
  m.setSolVal(sol,rr[j],float(R[j]));m.setSolVal(sol,t[j],float(center[j]@center[j]))
  for i in range(n):
   m.setSolVal(sol,a[j][i],float(B[j,i]));m.setSolVal(sol,zz[j][i],float(z[j,i]));m.setSolVal(sol,c[j][i],float(center[j,i]))
 for i in range(n):m.setSolVal(sol,xx[i],float(xi[i]+1e-9))
 transfer_admitted=m.addSol(sol,free=True)
 # addSol may reject a feasible solution if dominated by the original warm start.
 print('STRESS_STAGE optimize',flush=True);build=time.perf_counter()-st;m.setRealParam('limits/time',limit);s=time.perf_counter();m.optimize();solverwall=time.perf_counter()-s
 return dict(mode='scip_kernel_pair_cut_stress',status=str(m.getStatus()),elapsed=time.perf_counter()-st,solver_wall=solverwall,build_elapsed=build,primal=float(m.getPrimalbound()),dual=float(m.getDualbound()),gap=float(m.getGap()),nodes=int(m.getNNodes()),warm=warm,warm_admitted=bool(admitted),gram_error=err,transferred_value=transferred_value,transfer_admitted=bool(transfer_admitted),pair_count=len(pairs),cut_count=len(pairs)*p+p)
