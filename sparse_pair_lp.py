"""Sparse pair-consistency row-completion certificate for fixed occupancy profiles.
E is an arbitrary selected undirected graph. Unrepresented within-group distances
are bounded by perspective convex prefix sums. All LP dual values are replayed
with exact integer arithmetic; HiGHS is used only to choose multipliers.
"""
from fractions import Fraction as Fr
from itertools import combinations
import numpy as np, math,time,json
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from guarded import G,down
from occupancy_lower import H,profiles,cost_table,profile_lower
W=2**20

def graph_edges(D,k):
 n=len(D);E=set()
 if k>=n-1:return list(combinations(range(n),2))
 for i in range(n):
  oo=np.argsort(D[i],kind='stable');oo=oo[oo!=i]
  for j in list(oo[:k])+list(oo[-max(1,k//2):]):E.add(tuple(sorted((i,int(j)))))
 return sorted(E)
class PairModel:
 def __init__(self,D,C,k=6,triangle_limit=800,extra_edges=()):
  self.D=np.asarray(D,dtype=np.int64); self.n=len(D);self.C=Fr(str(C));n=self.n
  self.edges=sorted(set(graph_edges(D,k))|set(extra_edges));self.m=len(self.edges);self.lookup={e:i for i,e in enumerate(self.edges)}
  adj=[[]for _ in range(n)]
  for eid,(i,j)in enumerate(self.edges):adj[i].append((j,eid));adj[j].append((i,eid))
  self.adj=adj;self.omit=[];self.pref=[];self.T=max(1,n*int(D.max()));self.tris=[]
  for i in range(n):
   excluded={i,*[j for j,e in adj[i]]};v=sorted(int(D[i,j])for j in range(n)if j not in excluded);self.omit.append(v);self.pref.append([0]+list(np.cumsum(v,dtype=np.int64)))
  # deterministic triangles, high-distance triangles first for coverage, then cap
  neigh=[set(j for j,e in v)for v in adj]
  tri=[]
  for i,j in self.edges:
   for k in neigh[i]&neigh[j]:
    if k>j:tri.append((int(D[i,j])+int(D[i,k])+int(D[j,k]),i,j,k))
  self.tris=[(i,j,k)for _,i,j,k in sorted(tri,reverse=True)[:triangle_limit]]
 def build(self,sizes,assigned=None,steps=7,triangle=True):
  n=self.n;m=self.m;p=len(sizes);N=p*(2*n+m);D=self.D;T=self.T
  def x(i,j):return j*(2*n+m)+i
  def y(e,j):return j*(2*n+m)+n+e
  def t(i,j):return j*(2*n+m)+n+m+i
  # Integer unscaled rows, LP will be normalized exactly via positive float row scale.
  rr=[[],[]];cc=[[],[]];vv=[[],[]];bb=[[],[]]
  def add(kind,co,rhs):
   r=len(bb[kind]);co={i:int(v)for i,v in co.items()if v}
   rr[kind].extend([r]*len(co));cc[kind].extend(co.keys());vv[kind].extend(co.values());bb[kind].append(int(rhs))
  for i in range(n):add(0,{x(i,j):1 for j in range(p)},1)
  for j,s in enumerate(sizes):add(0,{x(i,j):1 for i in range(n)},s)
  if assigned:
   for j,inds in enumerate(assigned):
    for i in inds:add(0,{x(i,j):1},1)
  for j,s in enumerate(sizes):
   for eid,(i,h)in enumerate(self.edges):
    q=y(eid,j);add(1,{q:1,x(i,j):-1},0);add(1,{q:1,x(h,j):-1},0);add(1,{q:-1,x(i,j):1,x(h,j):1},1)
   for i in range(n):
    inc=[y(e,j)for _,e in self.adj[i]];o=len(self.omit[i]);r=s-1
    # selected degree <= r*x; all remaining within-group degree <= omitted_count*x
    if o==0:add(0,{**{q:1 for q in inc},x(i,j):-r},0)
    else:
     add(1,{**{q:1 for q in inc},x(i,j):-r},0);add(1,{**{q:-1 for q in inc},x(i,j):r-o},0)
     lo=max(0,r-len(inc));hi=min(r,o-1)
     if lo<=hi:
      ks=sorted(set([lo,hi]+[int(v)for v in np.linspace(lo,hi,min(steps,hi-lo+1))]))
     else:ks=[o-1]
     for k in ks:
      d=self.omit[i][k];P=int(self.pref[i][k]);add(1,{**{q:-d for q in inc},x(i,j):d*r+P-k*d,t(i,j):-T},0)
   if triangle:
    for i,h,k in self.tris:
     a=y(self.lookup[i,h],j);b=y(self.lookup[i,k],j);c=y(self.lookup[h,k],j)
     add(1,{a:1,b:1,c:-1,x(i,j):-1},0);add(1,{a:1,c:1,b:-1,x(h,j):-1},0);add(1,{b:1,c:1,a:-1,x(k,j):-1},0);add(1,{x(i,j):1,x(h,j):1,x(k,j):1,a:-1,b:-1,c:-1},1)
  # Cross-group edge mass <=1. (Can be implied in ideal hull, strengthens relaxation.)
  for e in range(m):add(1,{y(e,j):1 for j in range(p)},1)
  c=np.zeros(N,dtype=np.int64)
  for j,s in enumerate(sizes):
   a=min(Fr(1),s*self.C)*H/(s*s*G)
   for e,(i,h)in enumerate(self.edges):c[y(e,j)]=int(a*int(D[i,h]))
   if any(self.omit[i]for i in range(n)):
    v=int(a*T/2)
    for i in range(n):c[t(i,j)]=v
  out=[]
  for l in range(2):
   A=csr_matrix((np.asarray(vv[l],dtype=np.int64),(rr[l],cc[l])),shape=(len(bb[l]),N),dtype=np.int64);b=np.array(bb[l],dtype=np.int64)
   if len(b):sc=np.maximum(1,np.asarray(abs(A).max(axis=1).toarray(),dtype=np.int64).ravel());out.append((A,b,sc))
   else:out.append((A,b,np.ones(0,np.int64)))
  return c,out
 def solve(self,sizes,assigned=None,limit=.5,steps=7,triangle=True):
  st=time.perf_counter();c,((Ae,be,se),(Au,bu,su))=self.build(sizes,assigned,steps,triangle)
  rem=max(.01,limit-(time.perf_counter()-st));r=linprog(c.astype(float)/H,A_eq=Ae.multiply(1./se[:,None]).tocsr(),b_eq=be/se,A_ub=Au.multiply(1./su[:,None]).tocsr(),b_ub=bu/su,bounds=(0,1),method='highs',options={'time_limit':rem,'dual_feasibility_tolerance':1e-8,'primal_feasibility_tolerance':1e-8})
  out=dict(status=int(r.status),elapsed=time.perf_counter()-st,variables=len(c),constraints=Ae.shape[0]+Au.shape[0],edges=self.m,triangles=len(self.tris)if triangle else 0)
  if r.status!=0 or r.eqlin.marginals is None or r.ineqlin.marginals is None:return 0.,out
  # Quantize exact multipliers in units of H*W objective grid; any lambda is allowed,
  # inequality multiplier must be nonpositive. Compute exact sparse residual via Python integers.
  lam=[int(math.floor(float(u)*H*W/int(v)))for u,v in zip(r.eqlin.marginals,se)];mu=[min(0,int(math.floor(float(u)*H*W/int(v))))for u,v in zip(r.ineqlin.marginals,su)];res=[int(v)*W for v in c];val=0
  for A,b,weights in [(Ae,be,lam),(Au,bu,mu)]:
   for i,w in enumerate(weights):
    if w:
     val+=int(b[i])*w
     for k in range(A.indptr[i],A.indptr[i+1]):res[int(A.indices[k])]-=int(A.data[k])*w
  val+=sum(min(0,v)for v in res);out['numerator']=val;out['denominator']=H*W;out['lp_float_objective']=float(r.fun);out['elapsed']=time.perf_counter()-st;out['rounding_delta']=float(r.fun)-float(Fr(val,H*W));return max(0,down(Fr(val,H*W))),out

def profile_run(D,C,p,kmin,atmost=False,limit=18,k=6,steps=7):
 st=time.perf_counter();A=cost_table(D,C);lb={prof:max(0,down(Fr(profile_lower(A,prof),H)))for prof in profiles(len(D),p,kmin,atmost)};root=min(lb.values());M=PairModel(D,C,k=k);logs=[]
 # Strengthen weakest profile first; no skipping of unprocessed profile bounds.
 for x,_ in sorted(lb.items(),key=lambda q:q[1]):
  remaining=limit-(time.perf_counter()-st)
  if remaining<.15:break
  if len(x)==1:continue
  l,r=M.solve(x,limit=min(remaining,max(.3,limit/len(lb)*2)),steps=steps);old=lb[x];lb[x]=max(old,l);logs.append(dict(profile=x,old=old,new=lb[x],pair_lower=l,certificate=r))
 return dict(root=root,new=min(lb.values()),profiles=len(lb),processed=len(logs),strict=sum(r['new']>r['old']+1e-12 for r in logs),elapsed=time.perf_counter()-st,logs=logs)
if __name__=='__main__':
 from pathlib import Path
 from kernel_guarded import rbf_grids
 for line in open('kernel_pilot.jsonl'):
  r=json.loads(line);X=np.load(r['origin']).T;D,_=rbf_grids(X,r['sigma']);res=profile_run(D,r['C'],r['p'],r['minimum_size'],limit=15,k=4 if len(X)>100 else 6);res.update(dataset=r['dataset'],n=len(X),p=r['p'],C=r['C'],sigma=r['sigma'],primal=r['primal'],origin=r['origin']);print(r['dataset'],res['root'],res['new'],res['processed'],res['strict'],res['elapsed'],flush=True)
  with open('pair_lp_root_results.jsonl','a')as o:o.write(json.dumps(res)+'\n')
