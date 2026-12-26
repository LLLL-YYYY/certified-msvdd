"""Exact-integer certificate solver for a NEW budget-preserving weighted soft-ball
primal, in Euclidean or RBF Hilbert space. Not the original uniform MSVDD model.
Caps C_i=(n*C)*q_i/sum(q), exact rational; centre is any convex combination of
assigned features (no erroneous cap on normalized primal centre for mass<1).
At most p nonempty groups. All bounds are evaluated using exact distance grids.
"""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,math,time,itertools,heapq,json
from fractions import Fraction as Fr
from scipy.spatial.distance import cdist
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from guarded import F,G,Q,down,up,sumdown
from occupancy_lower import H,binary
from kernel_guarded import rbf_grids
from phase4_holdout import frozen_priors

def caps_from_prior(X,C,kind='local_dual'):
 w=frozen_priors(X)[kind];q=np.maximum(1,np.rint(w*(2**20)).astype(np.int64));B=len(X)*Fr(str(C));den=int(q.sum());return q,B,[B*int(v)/den for v in q]

def linear_grids(X):
 lo=np.floor(X*F).astype(np.int64);hi=np.ceil(X*F).astype(np.int64);n,d=X.shape;assert np.max(np.abs(X))<=4 and X.shape[1]<=64;maxdiff=int(hi.max())-int(lo.min());assert d*maxdiff**2<2**63
 DL=np.zeros((n,n),np.int64);DU=np.zeros_like(DL)
 for k in range(d):
  a=lo[:,k,None]-hi[None,:,k];b=hi[:,k,None]-lo[None,:,k];ll=np.maximum(0,np.maximum(a,-b));uu=np.maximum(np.abs(a),np.abs(b));DL+=ll*ll;DU+=uu*uu
 a=DL//(F*F//G);b=(DU+(F*F//G)-1)//(F*F//G);np.fill_diagonal(a,0);np.fill_diagonal(b,0);assert int(b.max())*Q<2**63;return a,b

def exact_pair(D,z):
 return sum(int(a)*int(b)for a,b in zip(z,D@z))//2

def cap_weights(cap,remaining,budget):
 """Two fixed feasible future weight vectors. Largest-r mass at most budget."""
 if remaining==0:return [np.zeros(len(cap),np.int64)]
 if budget<=0:return [np.zeros(len(cap),np.int64)]
 a=np.minimum(cap,budget//remaining);top=int(np.partition(cap,len(cap)-remaining)[-remaining:].sum());b=cap if top<=budget else np.array([int(x)*budget//top for x in cap],np.int64)
 out={v.tobytes():v for v in [a,b]}
 for v in out.values():assert np.all(v<=cap)and int(np.partition(v,len(v)-remaining)[-remaining:].sum())<=budget
 return list(out.values())

def cost_options(D,ids,U,w,cap,r):
 """For given assigned set and r future members, each option is fixed before
future membership. Mtop is upper bound on actual mass; nearest weighted rows
lower bound future pair mass. Includes zero-scaled old witness and 3/4 etc."""
 ids=np.asarray(ids,int);U=np.asarray(U,int);out={};du=D[np.ix_(U,U)];old=D[np.ix_(ids,ids)];cross=D[np.ix_(U,ids)]
 for scale in [0,2,3,4]:
  a=w*scale//4;m=int(a.sum());pair=exact_pair(old,a)if len(a)else 0;g=cross@a
  for b in cap_weights(cap,r,Q-m):
   M=m+(int(np.partition(b,len(b)-r)[-r:].sum())if r else 0)
   if M==0:const=0;row=np.zeros(len(U),np.int64)
   else:
    const=pair*H//(Q*M*G)
    if not r:row=np.zeros(len(U),np.int64)
    else:
     v=du*b[None,:];assert int(v.max())*r<2**63;pref=np.sort(v,axis=1)[:,:r].sum(axis=1,dtype=np.int64);den=2*Q*M*G;row=np.array([((2*int(j)*int(x)+int(j)*int(y))*H)//den for j,x,y in zip(b,g,pref)],np.int64)
   out[(const,row.tobytes())]=(const,row)
 return list(out.values())

def profile_bound(D,cap,ids,ws,U,sizes):
 rs=[s-len(ix)for s,ix in zip(sizes,ids)];U=np.asarray(U,int);r=len(U)
 if min(rs)<0 or sum(rs)!=r:return math.inf
 ops=[cost_options(D,ix,U,w,cap[U],rj)for ix,w,rj in zip(ids,ws,rs)];v=0
 if len(sizes)==1:return max(0.,down(Fr(max(a+int(x.sum())for a,x in ops[0]),H)))
 for a,x in ops[0]:
  for b,y in ops[1]:v=max(v,a+b+binary(x,y,rs[0]))
 return max(0.,down(Fr(v,H)))

class Hetero:
 def __init__(self,X,C,p=2,sigma=None,limit=8,q=None,grids=None,D=None,profile=True,total_budget=None):
  self.X=X;self.C=C;self.p=p;self.n=len(X);self.sigma=sigma;self.limit=limit;self.profile=profile;self.q,self.B,self.cf=caps_from_prior(X,C)if q is None else (np.array(q,np.int64),len(X)*Fr(str(C)),[len(X)*Fr(str(C))*int(v)/int(sum(q))for v in q]);self.qsum=int(self.q.sum());
  if total_budget is not None:
   self.B=Fr(total_budget);self.cf=[self.B*int(v)/self.qsum for v in self.q]
  self.cap=np.array([int(z*Q)for z in self.cf],np.int64);self.cap=np.minimum(self.cap,Q);self.caps=np.array([float(x)for x in self.cf]);self.D=(cdist(X,X,'sqeuclidean')if sigma is None else 2*(-np.expm1(-cdist(X,X,'sqeuclidean')/sigma)))if D is None else np.array(D,float);self.Dlo,self.Dhi=(linear_grids(X)if sigma is None else rbf_grids(X,sigma))if grids is None else grids;self.cache={};self.wcache={};self.nodes=0;self.ub=math.inf;self.best=None;self.upper_exact=None;self.eps=max(1e-7,self.D.max()*5e-7);self.den=2**24;assert int(self.Dhi.max())*self.den<2**63
 def fit(self,S):
  if S in self.cache:return self.cache[S]
  ix=np.array([i for i in range(self.n)if S>>i&1],int);n=len(ix)
  if not n:return (0.,0.,np.zeros(self.n),0.,ix,np.zeros(0,np.int64))
  D=self.D[np.ix_(ix,ix)];C=self.caps[ix];m=min(1.,float(C.sum()));a=C*(m/C.sum());g=D@a/m
  if m<C.sum()-1e-12:
   for _ in range(800):
    i=int(np.argmax(np.where(a<C-1e-13,g,-np.inf)));j=int(np.argmin(np.where(a>1e-13,g,np.inf)));dif=g[i]-g[j]
    if dif<1e-10 or i==j:break
    denom=2*D[i,j]/m;delta=min(C[i]-a[i],a[j],dif/denom if denom>0 else np.inf)
    if delta<1e-15:break
    a[i]+=delta;a[j]-=delta;g+=delta*(D[:,i]-D[:,j])/m
  a=np.clip(a,0,C);a*=min(1,1/a.sum());beta=a/a.sum();z=np.minimum(np.floor(a*Q).astype(np.int64),self.cap[ix]);assert int(z.sum())<=Q and np.all(z>=0);mass=int(z.sum());pair=exact_pair(self.Dlo[np.ix_(ix,ix)],z);L=max(0,down(Fr(pair,Q*mass*G)))if mass else 0.;var=beta@D@beta/2;dist=np.maximum(0,D@beta-var);rs=np.r_[0.,np.sort(dist)];obj=rs+(np.maximum(0,dist[None,:]-rs[:,None])*C[None,:]).sum(axis=1);j=int(obj.argmin());b=np.zeros(self.n);b[ix]=beta;ret=(L,float(obj[j]),b,float(rs[j]),ix,z);self.cache[S]=ret;return ret
 def update(self,masks):
  fs=[self.fit(s)for s in masks if s]
  if not fs:return
  Rs=[];B=[];slacks=[];W=[];den=self.den
  for f in fs:
   _,_,b,R,ix,_=f;w=np.floor(b[ix]*den).astype(np.int64);remaining=den-int(w.sum());w[int(np.argmax(b[ix]))]+=remaining;assert int(w.sum())==den and (w>=0).all();rr=max(0,int(round(R*G)));pair=exact_pair(self.Dlo[np.ix_(ix,ix)],w);hi=self.Dhi[:,ix]@w;sv=[max(0,int(x)*den-pair-rr*den*den)for x in hi];slacks.append(sv);bb=np.zeros(self.n);bb[ix]=w/den;B.append(bb);Rs.append(rr);W.append(dict(indices=ix.tolist(),weights=w.tolist(),denominator=den))
  weighted=sum(int(q)*min(s[i]for s in slacks)for i,q in enumerate(self.q));exact=Fr(sum(Rs),G)+self.B*Fr(weighted,self.qsum*G*den*den);upper=up(exact)
  if upper<self.ub:self.ub=upper;self.upper_exact=exact;self.best=(np.array(B),np.array(Rs)/G,list(masks),W)
 def warm(self):
  for k in range(1,self.p+1):
   for seed in [0,1,2]:
    lab=KMeans(n_clusters=k,n_init=1,random_state=seed).fit_predict(self.X)
    for _ in range(15):
     masks=[sum(1<<int(i)for i in np.flatnonzero(lab==j))for j in range(k)];masks=[s for s in masks if s];self.update(masks);fs=[self.fit(s)for s in masks];B=np.array([v[2]for v in fs]);R=np.array([v[3]for v in fs]);dist=self.D@B.T-np.einsum('ij,jk,ik->i',B,self.D,B)[None,:]/2-R[None,:];new=dist.argmin(axis=1)
     # Keep centres in their fixed assigned groups during fitting; primal upper can reassign freely.
     if len(masks)<k or np.array_equal(new,lab):break
     lab=new
 def run(self):
  st=time.perf_counter();deadline=st+self.limit;self.warm();n=self.n;allmask=(1<<n)-1;init=int(self.D.max(axis=1).argmax());closed=math.inf;front=[];cnt=itertools.count();root=[]
  # p=1 root lower is exact dual witness; all p=2 profiles anchored in group 0.
  f=self.fit(allmask);self.update((allmask,));closed=min(closed,f[0]);root.append(f[0]);
  if self.p==1:return self.result(st,closed,front,root)
  assert self.p==2
  U=np.delete(np.arange(n),init);ids=[np.array([init]),np.zeros(0,int)];ww=[self.fit(1<<init)[5],np.zeros(0,np.int64)]
  for s in range(1,n):
   sizes=(s,n-s);lb=profile_bound(self.Dlo,self.cap,ids,ww,U,sizes)if n<=80 else 0.;heapq.heappush(front,(lb,-1,next(cnt),(1<<init,0),allmask^(1<<init),sizes,False));root.append(lb)
  while front and time.perf_counter()<deadline:
   lb,nd,_,masks,rem,sizes,done=heapq.heappop(front);self.nodes+=1
   fs=[self.fit(s)for s in masks];lb=max(lb,sumdown(f[0]for f in fs))
   if lb>=self.ub-self.eps:closed=min(closed,lb);continue
   if not rem:self.update(masks);closed=min(closed,lb);continue
   U=np.array([i for i in range(n)if rem>>i&1],int);ids=[f[4]for f in fs];ws=[f[5]for f in fs]
   if not done and self.profile:
    lb=max(lb,profile_bound(self.Dlo,self.cap,ids,ws,U,sizes))
    if lb>=self.ub-self.eps:closed=min(closed,lb);continue
    if front and lb>front[0][0]+self.eps:heapq.heappush(front,(lb,nd,next(cnt),masks,rem,sizes,True));continue
   # branch heuristic only: farthest unassigned from current points; test each group.
   sel=[i for v in ids for i in v];i=int(U[self.D[np.ix_(U,sel)].min(axis=1).argmax()]);nr=rem^(1<<i)
   for j in range(2):
    if masks[j].bit_count()>=sizes[j]:continue
    nm=list(masks);nm[j]|=1<<i;b=max(lb,sumdown(self.fit(s)[0]for s in nm));
    if b>=self.ub-self.eps:closed=min(closed,b)
    else:heapq.heappush(front,(b,nd-1,next(cnt),tuple(nm),nr,sizes,False))
  return self.result(st,closed,front,root)
 def result(self,st,closed,front,root):
  lb=min(self.ub,closed,front[0][0]if front else math.inf);return dict(mode='heterocap_cert',status='interval_complete'if not front else 'timelimit',elapsed=time.perf_counter()-st,nodes=self.nodes,frontier=len(front),root_lower=min(root),primal=self.ub,dual=lb,gap=(self.ub-lb)/max(self.ub,1e-12),upper_exact_numerator=self.upper_exact.numerator,upper_exact_denominator=self.upper_exact.denominator,centers=self.best[0].tolist(),radii=self.best[1].tolist(),masks=[str(v)for v in self.best[2]],beta_witnesses=self.best[3],q=self.q.tolist(),total_cap=str(self.B),sigma=self.sigma)
