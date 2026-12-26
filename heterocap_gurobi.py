"""Same weighted objective MISOCO comparator. Linear explicit centres within train
box with safe M_i; kernel uses alpha supported on assigned points, sum alpha=1,
NOT alpha<=C_i (normalized primal centre need not satisfy dual caps). Exactly p
nonempty permitted: split off singleton never increases at-most-p optimum.
Gurobi14 restricted capacity, no bypass. Use strict numerical settings."""
import numpy as np,time,json,math
from pathlib import Path
from scipy.spatial.distance import cdist
import gurobipy as gp
from gurobipy import GRB
from heterocap_cert import Hetero,caps_from_prior

def gurobi(X,caps,p,sigma,limit):
 st=time.perf_counter();n,d=X.shape;m=gp.Model();m.Params.OutputFlag=0;m.Params.Threads=1;m.Params.TimeLimit=limit;m.Params.MIPGap=1e-6;m.Params.NumericFocus=3;m.Params.FeasibilityTol=1e-8;m.Params.ScaleFlag=2
 R=m.addVars(p,lb=0.);xi=m.addVars(n,lb=0.);z=m.addVars(n,p,vtype=GRB.BINARY);m.setObjective(gp.quicksum(R[j]for j in range(p))+gp.quicksum(float(caps[i])*xi[i]for i in range(n)),GRB.MINIMIZE)
 for i in range(n):m.addConstr(gp.quicksum(z[i,j]for j in range(p))==1)
 for j in range(p):m.addConstr(gp.quicksum(z[i,j]for i in range(n))>=1)
 if sigma is None:
  lo=X.min(axis=0);hi=X.max(axis=0);M=(np.maximum(abs(X-lo),abs(X-hi))**2).sum(axis=1);c={(j,k):m.addVar(lb=float(lo[k]),ub=float(hi[k]))for j in range(p)for k in range(d)}
  for j in range(p):
   for i in range(n):m.addQConstr(gp.quicksum((float(X[i,k])-c[j,k])*(float(X[i,k])-c[j,k])for k in range(d))<=R[j]+xi[i]+float(M[i])*(1-z[i,j]))
 else:
  K=np.exp(-cdist(X,X,'sqeuclidean')/sigma);a=m.addVars(n,p,lb=0.,ub=1.)
  for j in range(p):
   m.addConstr(gp.quicksum(a[i,j]for i in range(n))==1);quad=gp.quicksum(float(K[k,l])*a[k,j]*a[l,j]for k in range(n)for l in range(n))
   for i in range(n):m.addConstr(a[i,j]<=z[i,j]);m.addQConstr(1.-2*gp.quicksum(float(K[i,k])*a[k,j]for k in range(n))+quad<=R[j]+xi[i]+2*(1-z[i,j]))
 for j in range(p-1):m.addConstr(R[j]<=R[j+1])
 m.update()
 try:m.optimize()
 except gp.GurobiError as e:return dict(mode='gurobi_weighted',status='solver_error',error=str(e),elapsed=time.perf_counter()-st)
 r=dict(mode='gurobi_weighted',status=int(m.Status),elapsed=time.perf_counter()-st,solver_time=m.Runtime,dual=float(m.ObjBound),nodes=m.NodeCount)
 if m.SolCount:r.update(primal=float(m.ObjVal),gap=float(m.MIPGap))
 return r
if __name__=='__main__':
 for name in ['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']:
  f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'));X=np.load(f).T[:18];C=.2;q,B,caps=caps_from_prior(X,C);sigma=float(np.median(cdist(X,X,'sqeuclidean')))
  for metric in [None,sigma]:
   for mode in ['gurobi','ours']:
    st=time.perf_counter();r=gurobi(X,caps,2,metric,5)if mode=='gurobi'else Hetero(X,C,2,metric,limit=5,q=q).run();r.update(dataset=name,n=len(X),C=C,sigma=metric,total_elapsed=time.perf_counter()-st,origin=str(f),cap_total=str(B),q=q.tolist());print(name,'linear'if metric is None else 'rbf',r['mode'],r['status'],r.get('gap'),r['total_elapsed'],flush=True)
    with open('heterocap_gurobi_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
