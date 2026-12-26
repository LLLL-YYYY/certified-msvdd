"""Paper-matched kernel model: exact sum alpha=1, cap C*z, safe RBF M=2.
Same-machine restricted-license Gurobi14; no comparison with different model.
"""
import time,json,numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist
from kernel_occupancy import KernelOccupancy
import gurobipy as gp
from gurobipy import GRB

def gurobi(X,C,p,sigma,cap):
 st=time.perf_counter();n=len(X);K=np.exp(-cdist(X,X,'sqeuclidean')/sigma);m=gp.Model();m.Params.OutputFlag=0;m.Params.Threads=1;m.Params.TimeLimit=cap;m.Params.MIPGap=1e-6;m.Params.ScaleFlag=2
 R=m.addVars(p,lb=0.);xi=m.addVars(n,lb=0.);z=m.addVars(n,p,vtype=GRB.BINARY);a=m.addVars(n,p,lb=0.,ub=C)
 m.setObjective(gp.quicksum(R[j]for j in range(p))+C*gp.quicksum(xi[i]for i in range(n)),GRB.MINIMIZE)
 for j in range(p):
  m.addConstr(gp.quicksum(a[i,j]for i in range(n))==1)
  quad=gp.quicksum(float(K[k,l])*a[k,j]*a[l,j]for k in range(n)for l in range(n))
  for i in range(n):
   m.addConstr(a[i,j]<=C*z[i,j]);m.addQConstr(z[i,j]*float(K[i,i])-2*gp.quicksum(float(K[i,k])*a[k,j]for k in range(n))+quad<=R[j]+xi[i]+2*(1-z[i,j]))
 for i in range(n):m.addConstr(gp.quicksum(z[i,j]for j in range(p))==1)
 for j in range(p-1):m.addConstr(R[j]<=R[j+1])
 m.update()
 try:m.optimize()
 except gp.GurobiError as e:return dict(mode='paper_rbf_gurobi14',status='solver_error',error=str(e),elapsed=time.perf_counter()-st)
 r=dict(mode='paper_rbf_gurobi14',status=int(m.Status),elapsed=time.perf_counter()-st,solver_time=m.Runtime,dual=float(m.ObjBound),nodes=m.NodeCount)
 if m.SolCount:r.update(primal=float(m.ObjVal),gap=float(m.MIPGap))
 return r
if __name__=='__main__':
 for name in ['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']:
  f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'));XX=np.load(f).T
  for C in [.2,.4]:
   X=XX[:18];sigma=float(np.median(cdist(X,X,'sqeuclidean')))
   for mode in ['gurobi','ours']:
    st=time.perf_counter();r=gurobi(X,C,2,sigma,5)if mode=='gurobi' else KernelOccupancy(X,C,2,sigma,limit=5).run();r.update(dataset=name,n=len(X),p=2,C=C,sigma=sigma,origin=str(f),total_elapsed=time.perf_counter()-st);print(name,C,r['mode'],r.get('status'),r.get('gap'),r['total_elapsed'],flush=True)
    with open('kernel_gurobi_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
