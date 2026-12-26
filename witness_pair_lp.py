"""Multi-witness epigraph on sparse pair-consistency LP. For any group of size s,
restrict a globally feasible cap vector to the selected members; normalize by the
largest-s mass (upper bound on true retained mass). Nonnegative omitted pair
terms may be ignored; graph includes initial dual support cliques. All constraints
and LP dual replayed in integer objective grid."""
import math,time,json,numpy as np
from fractions import Fraction as Fr
from itertools import combinations
from scipy.sparse import csr_matrix,hstack,vstack
from scipy.optimize import linprog,linear_sum_assignment
from sparse_pair_lp import PairModel,W
from occupancy_lower import H,cost_table,profiles,profile_lower
from guarded import G,Q,down
from response_screen import fit_ball

def witness(D,ix,C):
 a,b,v,R,o=fit_ball(D[np.ix_(ix,ix)],C);z=np.zeros(len(D),np.int64);cap=int(Fr(str(C))*Q);z[ix]=np.minimum(np.floor(np.maximum(a,0)*Q).astype(np.int64),cap);assert int(z.sum())<=Q;return z

def support_edges(ws,maxsupport=36):
 E=set()
 for w in ws:
  ix=np.flatnonzero(w)
  if len(ix)>maxsupport:ix=np.argsort(-w,kind='stable')[:maxsupport]
  E.update(tuple(sorted(map(int,e)))for e in combinations(ix,2))
 return E
class WitnessPair(PairModel):
 def __init__(self,Dlo,C,k=4,witnesses=(),tri=400):
  self.pool=[np.array(w,dtype=np.int64)for w in witnesses];super().__init__(Dlo,C,k,tri,support_edges(self.pool));self.Vscale=max(1,(int(Dlo.max())*H+G-1)//G)
 def extended(self,sizes,assigned=None,steps=7,triangle=True):
  c,con=self.build(sizes,assigned,steps,triangle);n=self.n;m=self.m;p=len(sizes);N=len(c);rr=[];cc=[];vv=[];bb=[]
  def add(co):
   q=len(bb);co={i:int(v)for i,v in co.items()if v};rr.extend([q]*len(co));cc.extend(co.keys());vv.extend(co.values());bb.append(0)
  for j,s in enumerate(sizes):
   off=j*(2*n+m);add({**{off+i:int(c[off+i])for i in range(2*n+m)if c[off+i]},N+j:-self.Vscale})
   for w in self.pool:
    assert len(w)==n and (w>=0).all() and int(w.sum())<=Q and int(w.max())<=int(self.C*Q)
    mass=int(np.partition(w,n-s)[-s:].sum())
    if not mass:continue
    den=Q*mass*G;dct={}
    for e,(i,h)in enumerate(self.edges):
     if w[i] and w[h]:dct[off+n+e]=(int(w[i])*int(w[h])*int(self.D[i,h])*H)//den
    if dct:add({**dct,N+j:-self.Vscale})
  A=csr_matrix((vv,(rr,cc)),shape=(len(bb),N+p),dtype=np.int64);out=[]
  for k,(B,b,sc)in enumerate(con):
   B=hstack([B,csr_matrix((B.shape[0],p),dtype=np.int64)],format='csr');
   if k==1:
    B=vstack([B,A],format='csr');b=np.r_[b,np.array(bb,np.int64)];sc=np.maximum(1,np.asarray(abs(B).max(axis=1).toarray(),dtype=np.int64).ravel())
   out.append((B,b,sc))
  return np.r_[np.zeros(N,np.int64),np.full(p,self.Vscale,np.int64)],out
 def solve_w(self,sizes,limit=1.):
  st=time.perf_counter();c,((Ae,be,se),(Au,bu,su))=self.extended(sizes);N=len(c);rem=max(.01,limit-(time.perf_counter()-st));r=linprog(c/H,A_eq=Ae.multiply(1./se[:,None]).tocsr(),b_eq=be/se,A_ub=Au.multiply(1./su[:,None]).tocsr(),b_ub=bu/su,bounds=(0,1),method='highs',options={'time_limit':rem,'dual_feasibility_tolerance':1e-8,'primal_feasibility_tolerance':1e-8});o=dict(status=int(r.status),elapsed=time.perf_counter()-st,nw=len(self.pool),edges=self.m,variables=N)
  if r.status!=0 or r.eqlin.marginals is None:return 0.,o,None
  lam=[int(math.floor(float(u)*H*W/int(v)))for u,v in zip(r.eqlin.marginals,se)];mu=[min(0,int(math.floor(float(u)*H*W/int(v))))for u,v in zip(r.ineqlin.marginals,su)];res=[int(v)*W for v in c];val=0
  for A,b,weights in [(Ae,be,lam),(Au,bu,mu)]:
   for i,w in enumerate(weights):
    if w:
     val+=int(b[i])*w
     for k in range(A.indptr[i],A.indptr[i+1]):res[int(A.indices[k])]-=int(A.data[k])*w
  val+=sum(min(0,v)for v in res);o.update(numerator=val,denominator=H*W,elapsed=time.perf_counter()-st,lp_objective=float(r.fun));return max(0,down(Fr(val,H*W))),o,r.x

def screen(Dlo,D,C,p,kmin,labels,limit=14):
 n=len(D);st=time.perf_counter();A=cost_table(Dlo,C);profs={s:down(Fr(profile_lower(A,s),H))for s in profiles(n,p,kmin,False)};root=min(profs.values());pool=[witness(D,np.flatnonzero(labels==j),C)for j in range(p)if (labels==j).any()];M=WitnessPair(Dlo,C,k=4,witnesses=pool);logs=[];seen={w.tobytes()for w in pool}
 for s,_ in sorted(profs.items(),key=lambda q:q[1]):
  rem=limit-(time.perf_counter()-st)
  if rem<.12:break
  l,o,x=M.solve_w(s,limit=min(rem,max(.45,limit/len(profs)*2)));old=profs[s];profs[s]=max(old,l);logs.append(dict(profile=s,old=old,new=profs[s],cert=o))
  if x is not None and len(M.pool)<12:
   labels_prob=np.column_stack([x[j*(2*n+M.m):j*(2*n+M.m)+n]for j in range(p)]);slots=np.repeat(np.arange(p),s);rows,cols=linear_sum_assignment(-labels_prob[:,slots]);lab=np.empty(n,dtype=int);lab[rows]=slots[cols]
   for j in range(p):
    w=witness(D,np.flatnonzero(lab==j),C)
    if w.tobytes()not in seen:M.pool.append(w);seen.add(w.tobytes())
 return dict(root=root,new=min(profs.values()),processed=len(logs),profiles=len(profs),strict=sum(q['new']>q['old']+1e-10 for q in logs),elapsed=time.perf_counter()-st,pool=len(M.pool),logs=logs)
if __name__=='__main__':
 from kernel_guarded import rbf_grids
 from scipy.spatial.distance import cdist
 import json
 for q in map(json.loads,open('kernel_pilot.jsonl')):
  X=np.load(q['origin']).T;Dlo,_=rbf_grids(X,q['sigma']);D=2*(-np.expm1(-cdist(X,X,'sqeuclidean')/q['sigma']));lab=np.zeros(len(X),int)
  for j,m in enumerate(q['assignment_masks']):
   for i in range(len(X)):
    if int(m)>>i&1:lab[i]=j
  r=screen(Dlo,D,q['C'],q['p'],q['minimum_size'],lab,limit=12);r.update(dataset=q['dataset'],n=len(X),p=q['p'],C=q['C'],origin=q['origin'],primal=q['primal']);print(r['dataset'],r['root'],r['new'],r['processed'],r['strict'],r['elapsed'],flush=True)
  with open('witness_pair_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
