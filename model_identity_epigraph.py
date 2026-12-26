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

def epigraph(X,C,sigma,grids,limit=12):
 st=time.perf_counter();n=len(X);p=2;K=np.exp(-cdist(X,X,'sqeuclidean')/sigma);l,U=np.linalg.eigh(K);A=U*np.sqrt(np.maximum(l,0));err=float(np.max(np.abs(A@A.T-K)));assert err<1e-10
 # Shared warm start, no evaluation data.
 g=KernelGuarded(X,C,p,sigma,grids=grids,limit=limit);g.warm();B,R=g.best[:2];z=np.array([[int(s)>>i&1 for i in range(n)]for s in g.best[2]]);o=R.argsort();B=B[o];R=R[o];z=z[o];center=B@A;dd=cdist(A,center,'sqeuclidean').T;xi=np.maximum(0,(z*(dd-R[:,None])).sum(axis=0));warm=float(R.sum()+C*xi.sum())
 m=Model('kernel_misoco_epigraph');m.hideOutput();m.setIntParam('parallel/maxnthreads',1);m.setRealParam('limits/gap',1e-6);m.setRealParam('numerics/feastol',1e-8)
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
 m.addCons(rr[0]<=rr[1]);m.setObjective(quicksum(rr)+C*quicksum(xx),'minimize')
 sol=m.createSol()
 for j in range(p):
  m.setSolVal(sol,rr[j],float(R[j]));m.setSolVal(sol,t[j],float(center[j]@center[j]));
  for i in range(n):m.setSolVal(sol,a[j][i],float(B[j,i]));m.setSolVal(sol,zz[j][i],float(z[j,i]));m.setSolVal(sol,c[j][i],float(center[j,i]))
 for i in range(n):m.setSolVal(sol,xx[i],float(xi[i]+1e-9))
 admitted=m.addSol(sol,free=True);build=time.perf_counter()-st;m.setRealParam('limits/time',limit);s=time.perf_counter();m.optimize();solverwall=time.perf_counter()-s
 return dict(mode='scip_kernel_shared_epigraph',status=str(m.getStatus()),elapsed=time.perf_counter()-st,solver_wall=solverwall,build_elapsed=build,primal=float(m.getPrimalbound()),dual=float(m.getDualbound()),gap=float(m.getGap()),nodes=int(m.getNNodes()),warm=warm,warm_admitted=bool(admitted),gram_error=err)
if __name__=='__main__':
 for q in map(json.loads,open('kernel_pilot.jsonl')):
  X=np.load(q['origin']).T;st=time.perf_counter();grids=rbf_grids(X,q['sigma']);gt=time.perf_counter()-st
  for mode in ['ours','scip']:
   r=CoreTableSolver(X,q['C'],2,q['sigma'],grids=grids,limit=12).run()if mode=='ours'else epigraph(X,q['C'],q['sigma'],grids,limit=12);r.update(dataset=q['dataset'],C=q['C'],p=2,n=len(X),sigma=q['sigma'],origin=q['origin'],grid_elapsed=gt,total_elapsed=r['elapsed']+gt);print(r['dataset'],r['mode'],r['status'],r['gap'],r['total_elapsed'],r.get('warm_admitted'),flush=True)
   with open('model_identity_epigraph_runs.jsonl','a')as o:o.write(json.dumps(r)+'\n')
