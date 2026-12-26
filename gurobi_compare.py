"""Matched original repository model, with only single-thread and time controls changed.
No claim of original runtime on the authors' computer."""
import numpy as np,time,json,itertools,sys
from scipy.spatial.distance import cdist
import gurobipy as gp
from gurobipy import GRB
from pathlib import Path
from bnb import Solver

def solve(X,C,p,seconds=10,repo=True):
 t0=time.perf_counter();n,d=X.shape;D=cdist(X,X,'sqeuclidean');M=float(D.max());m=gp.Model();m.Params.OutputFlag=0;m.Params.Threads=1;m.Params.TimeLimit=seconds;m.Params.ScaleFlag=2;m.Params.MIPGap=1e-5
 c=m.addVars(p,d,lb=-GRB.INFINITY,name='c');R=m.addVars(p,ub=M/4 if repo else M,name='R');xi=m.addVars(n,ub=M/4 if repo else M,name='xi');z=m.addVars(n,p,vtype=GRB.BINARY,name='z')
 m.setObjective(gp.quicksum(R[j] for j in range(p))+C*gp.quicksum(xi[i] for i in range(n)), GRB.MINIMIZE)
 for i in range(n):
  for j in range(p):m.addConstr(gp.quicksum((float(X[i,k])-c[j,k])*(float(X[i,k])-c[j,k]) for k in range(d))<=R[j]+xi[i]+(M if repo else float(D[i].max()))*(1-z[i,j]))
  m.addConstr(gp.quicksum(z[i,j] for j in range(p))==1)
 m.addConstrs((R[j]<=R[j+1] for j in range(p-1)));m.update()
 try:m.optimize()
 except gp.GurobiError as e:return dict(mode='official_repo_gurobi14' if repo else 'paper_gurobi14',status='solver_error',message=str(e),elapsed=time.perf_counter()-t0)
 ret=dict(mode='official_repo_gurobi14' if repo else 'paper_gurobi14',status=m.Status,elapsed=time.perf_counter()-t0,solver_time=m.Runtime,nodes=m.NodeCount,dual=m.ObjBound,version=list(gp.gurobi.version()))
 if m.SolCount:
  centers=np.array([[c[j,k].X for k in range(d)]for j in range(p)]);radii=np.array([R[j].X for j in range(p)]);ret.update(primal=m.ObjVal,gap=m.MIPGap,centers=centers.tolist(),radii=radii.tolist(),replayed_objective=float(radii.sum()+C*np.maximum(0,(cdist(X,centers,'sqeuclidean')-radii).min(axis=1)).sum()))
 return ret
if __name__=='__main__':
 for name in ['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']:
  f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'));X=np.load(f).T
  for n,C,p in [(18,.15,2),(18,.4,2),(len(X),.1,2)]:
   for mode in ['gurobi','branch']:
    r=solve(X[:n],C,p,seconds=10) if mode=='gurobi' else Solver(X[:n],C,p,limit=10,lookahead=True).run()
    r.update(dataset=name,C=C,p=p,n=n,origin=str(f));
    with open('gurobi_compare.jsonl','a') as fo:fo.write(json.dumps(r)+'\n')
    print(name,n,C,mode,r.get('status'),r.get('primal'),r.get('dual'),r.get('elapsed'),flush=True)
