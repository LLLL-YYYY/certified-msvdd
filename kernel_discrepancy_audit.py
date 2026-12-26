"""Investigate BCWO C=.2 numerical gap without claiming a superior true optimum."""
import numpy as np,json,time
from scipy.spatial.distance import cdist
import gurobipy as gp
from gurobipy import GRB
rows=[x for x in map(json.loads,open('kernel_gurobi_results.jsonl'))if x['dataset']=='BCWO'and x['C']==.2];r=rows[1];X=np.load(r['origin']).T[:18];K=np.exp(-cdist(X,X,'sqeuclidean')/r['sigma']);n=len(X);p=2;C=.2;B=np.array(r['centers']);R=np.array(r['radii']);z=np.array([[int(int(s)>>i&1)for i in range(n)]for s in r['assignment_masks']]);o=R.argsort();B=B[o];R=R[o];z=z[o];dist=1-2*B@K+np.einsum('ij,jk,ik->i',B,K,B)[:,None];xi=np.maximum(0,(z*(dist-R[:,None])).sum(axis=0));feasible=float(R.sum()+C*xi.sum())
assert np.allclose(B.sum(axis=1),1) and np.max(B*(1-z))==0 and np.max(B)<=C+1e-12 and np.all(z.sum(axis=0)==1)
for warm in [False,True]:
 m=gp.Model();m.Params.OutputFlag=0;m.Params.Threads=1;m.Params.TimeLimit=15;m.Params.MIPGap=1e-7;m.Params.NumericFocus=3;m.Params.FeasibilityTol=1e-8;m.Params.ScaleFlag=2
 rr=m.addVars(p);xx=m.addVars(n);zz=m.addVars(n,p,vtype=GRB.BINARY);a=m.addVars(n,p,ub=C);m.setObjective(gp.quicksum(rr[j]for j in range(p))+C*gp.quicksum(xx[i]for i in range(n)),GRB.MINIMIZE)
 for j in range(p):
  m.addConstr(gp.quicksum(a[i,j]for i in range(n))==1);quad=gp.quicksum(float(K[k,l])*a[k,j]*a[l,j]for k in range(n)for l in range(n));
  for i in range(n):m.addConstr(a[i,j]<=C*zz[i,j]);m.addQConstr(zz[i,j]-2*gp.quicksum(float(K[i,k])*a[k,j]for k in range(n))+quad<=rr[j]+xx[i]+2*(1-zz[i,j]))
 for i in range(n):m.addConstr(gp.quicksum(zz[i,j]for j in range(p))==1)
 m.addConstr(rr[0]<=rr[1]);m.update()
 if warm:
  for j in range(p):
   rr[j].Start=R[j]
   for i in range(n):zz[i,j].Start=int(z[j,i]);a[i,j].Start=B[j,i]
  for i in range(n):xx[i].Start=xi[i]+1e-10
 m.optimize();out=dict(warm=warm,feasible_replay=feasible,expected_upper=r['primal'],status=int(m.Status),bound=float(m.ObjBound),obj=float(m.ObjVal)if m.SolCount else None,gap=float(m.MIPGap)if m.SolCount else None,runtime=m.Runtime);print(out,flush=True)
 with open('kernel_discrepancy_audit.jsonl','a')as f:f.write(json.dumps(out)+'\n')
