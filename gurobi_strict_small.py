"""Direct commercial solver control on all legally runnable 18-row slices.
Same published exact-unit-mass model; original repository separately uses
mass tolerance, tested in model_identity_pinned_gurobi.py. No license bypass.
Three isolated sequential repetitions, rotate method order.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import time,json,numpy as np,hashlib
from pathlib import Path
from scipy.spatial.distance import cdist
import gurobipy as gp
from gurobipy import GRB
from kernel_guarded import KernelGuarded,rbf_grids
from kernel_occupancy import KernelOccupancy

def solve(X,C,sigma,grid,shared,limit=5):
 st=time.perf_counter();n=len(X);p=2;K=np.exp(-cdist(X,X,'sqeuclidean')/sigma);g=KernelGuarded(X,C,p,sigma,grids=grid);g.warm();B,Rr=g.best[:2];z0=np.array([[int(s)>>i&1 for i in range(n)]for s in g.best[2]]);o=Rr.argsort();B=B[o];Rr=Rr[o];z0=z0[o]
 ds=1-2*B@K+np.einsum('ij,jk,ik->i',B,K,B)[:,None];xi0=np.maximum(0,(z0*(ds-Rr[:,None])).sum(0))
 m=gp.Model();m.Params.OutputFlag=0;m.Params.Threads=1;m.Params.TimeLimit=limit;m.Params.MIPGap=1e-6;m.Params.ScaleFlag=2;m.Params.NumericFocus=3;m.Params.FeasibilityTol=1e-8
 R=m.addVars(p,lb=0.);xi=m.addVars(n,lb=0.);z=m.addVars(n,p,vtype=GRB.BINARY);a=m.addVars(n,p,lb=0.,ub=C);t=m.addVars(p,lb=0.,ub=1.) if shared else None
 m.setObjective(gp.quicksum(R[j]for j in range(p))+C*gp.quicksum(xi[i]for i in range(n)),GRB.MINIMIZE)
 for j in range(p):
  m.addConstr(gp.quicksum(a[i,j]for i in range(n))==1);quad=gp.quicksum(float(K[k,l])*a[k,j]*a[l,j]for k in range(n)for l in range(n))
  if shared:m.addQConstr(quad<=t[j])
  for i in range(n):
   m.addConstr(a[i,j]<=C*z[i,j]);m.addQConstr(float(K[i,i])-2*gp.quicksum(float(K[i,k])*a[k,j]for k in range(n))+(t[j]if shared else quad)<=R[j]+xi[i]+2*(1-z[i,j]))
 for i in range(n):m.addConstr(gp.quicksum(z[i,j]for j in range(p))==1)
 m.addConstr(R[0]<=R[1]);m.update()
 for j in range(p):
  R[j].Start=Rr[j]
  if shared:t[j].Start=float(B[j]@K@B[j])
  for i in range(n):z[i,j].Start=int(z0[j,i]);a[i,j].Start=float(B[j,i])
 for i in range(n):xi[i].Start=float(xi0[i]+1e-10)
 m.optimize()
 r=dict(mode='gurobi_shared'if shared else 'gurobi_direct',status=int(m.Status),elapsed=time.perf_counter()-st,solver_wall=float(m.Runtime),dual=float(m.ObjBound),nodes=float(m.NodeCount),warm=float(Rr.sum()+C*xi0.sum()),solution_count=int(m.SolCount))
 if m.SolCount:r.update(primal=float(m.ObjVal),gap=float(m.MIPGap))
 return r
if __name__=='__main__':
 out=Path('gurobi_strict_small_results.jsonl');done=set()
 if out.exists():done={(r['dataset'],r['C'],r['timing_rep'],r['comparison'])for r in map(json.loads,out.read_text().splitlines())}
 for name in ['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']:
  f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'));X=np.load(f).T[:18];sig=float(np.median(cdist(X,X,'sqeuclidean')));st=time.perf_counter();grid=rbf_grids(X,sig);gt=time.perf_counter()-st
  for C in [.2,.4]:
   for rep in range(3):
    order=['ours','direct','shared'];order=order[rep:]+order[:rep]
    for mode in order:
     if (name,C,rep,mode) in done:continue
     if mode=='ours':r=KernelOccupancy(X,C,2,sig,grids=grid,limit=5).run()
     else:r=solve(X,C,sig,grid,mode=='shared')
     r.update(dataset=name,C=C,n=18,p=2,sigma=sig,timing_rep=rep,comparison=mode,grid_elapsed=gt,total_elapsed=r['elapsed']+gt,origin=str(f),data_sha256=hashlib.sha256(X.astype('<f8').tobytes()).hexdigest(),search_budget=5)
     print(name,C,rep,mode,r['status'],r.get('primal'),r.get('dual'),r['total_elapsed'],flush=True)
     with open(out,'a')as o:o.write(json.dumps(r)+'\n')
