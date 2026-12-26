"""Certified RBF Hilbert-space MSVDD. Exact decimal exp enclosures, capped rational
coefficients, cardinality-respecting assignments; core relaxation can drop minimum size.
"""
import math,time,json
from fractions import Fraction as Fr
from decimal import Decimal,localcontext,ROUND_FLOOR,ROUND_CEILING,ROUND_HALF_EVEN
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from guarded import Guarded,F,Q,G,down,up,sumdown
from bnb import Solver

def exact_exp_bounds(num,den):
 # exp argument = -num/den. Division rounded directed, Decimal.exp is correctly
 # rounded ROUND_HALF_EVEN. Neighbor representables enclose true endpoint exp.
 with localcontext() as ctx:
  ctx.prec=45;ctx.rounding=ROUND_FLOOR
  low=Decimal(-int(num))/Decimal(int(den));ctx.rounding=ROUND_CEILING
  high=Decimal(-int(num))/Decimal(int(den));ctx.rounding=ROUND_HALF_EVEN
  el=low.exp().next_minus();eh=high.exp().next_plus()
  return max(Decimal(0),el),min(Decimal(1),eh)

def rbf_grids(X,sigma):
 sf=Fr(str(sigma));assert sf>0 and np.isfinite(X).all() and X.shape[1]<=64
 lo=np.floor(X*F).astype(np.int64);hi=np.ceil(X*F).astype(np.int64);n,d=X.shape
 maxdiff=int(hi.max())-int(lo.min());assert d*maxdiff**2<2**63
 DL=np.zeros((n,n),np.int64);DU=np.zeros_like(DL)
 for k in range(d):
  dif1=lo[:,k,None]-hi[None,:,k];dif2=hi[:,k,None]-lo[None,:,k]
  ll=np.maximum(0,np.maximum(dif1,-dif2));uu=np.maximum(np.abs(dif1),np.abs(dif2));DL+=ll*ll;DU+=uu*uu
 a=np.zeros_like(DL);b=np.zeros_like(DL);den=F*F*sf.numerator;cache={}
 def ex(v):
  if v not in cache:cache[v]=exact_exp_bounds(v*sf.denominator,den)
  return cache[v]
 for i in range(n):
  for j in range(i):
   _,eh=ex(int(DL[i,j]));el,_=ex(int(DU[i,j]))
   with localcontext() as ctx:
    ctx.prec=45;ctx.rounding=ROUND_FLOOR;lv=int((2*(1-eh)*G).to_integral_value(rounding=ROUND_FLOOR));ctx.rounding=ROUND_CEILING;uv=int((2*(1-el)*G).to_integral_value(rounding=ROUND_CEILING))
   a[i,j]=a[j,i]=max(0,lv);b[i,j]=b[j,i]=min(2*G,uv)
 return a,b

def assign_minimum(cost,kmin):
 # fixed centers, minimizer of separable cost subject to kmin per group
 n,p=cost.shape;assert n>=p*kmin
 base=np.argmin(cost,axis=1)
 if kmin:
  inc=cost-cost[np.arange(n),base,None];slots=np.repeat(np.arange(p),kmin);rows,cols=linear_sum_assignment(inc[:,slots]);base[rows]=slots[cols]
 return base

class KernelGuarded(Guarded):
 def __init__(self,X,C,p,sigma,limit=8,constrained=True,grids=None):
  Solver.__init__(self,X,C,p,limit,True);self.cf=Fr(str(C));self.cap=int(self.cf*Q);self.D=2*(-np.expm1(-cdist(X,X,'sqeuclidean')/sigma));self.sigma=sigma
  self.Dlo,self.Dhi=rbf_grids(X,sigma) if grids is None else grids
  self.witness={};self.upper_exact=None;self.eps=max(1e-7,self.D.max()*4e-7);self.kmin=math.ceil(1/self.cf) if constrained else 0;self.constrained=constrained
  if constrained and p*self.kmin>self.n:raise ValueError('infeasible cardinality')
  self.beta_den=(2**24)*self.cf.denominator;assert self.beta_den*2*G<2**63
 def fit(self,S):
  if S in self.cache:return self.cache[S]
  ind=np.array([i for i in range(self.n) if S>>i&1],dtype=int);s=len(ind);C=self.C
  if not s:return (0.,0.,np.zeros(self.n),0.,ind,np.zeros(0))
  D=self.D[np.ix_(ind,ind)];m=min(1.,s*C);a=np.full(s,m/s);g=D@a/m
  if m<s*C-1e-12:
   for _ in range(1000):
    i=int(np.argmax(np.where(a<C-1e-13,g,-np.inf)));j=int(np.argmin(np.where(a>1e-13,g,np.inf)));dif=g[i]-g[j]
    if dif<1e-10 or i==j:break
    dn=2*D[i,j]/m;delta=min(C-a[i],a[j],dif/dn if dn>0 else np.inf)
    if delta<1e-15:break
    a[i]+=delta;a[j]-=delta;g+=delta*(D[:,i]-D[:,j])/m
  a=np.clip(a,0,C);a*=min(1,1/a.sum());beta=a/a.sum();z=self.quant(a);v,N=self.guard_value(ind,z);self.witness[tuple(ind)]=(z,N)
  dst=np.maximum(0,D@beta-beta@D@beta/2);R=np.r_[0.,np.sort(dst)];obj=R+C*np.maximum(0,dst[None,:]-R[:,None]).sum(axis=1);k=int(obj.argmin());b=np.zeros(self.n);b[ind]=beta;ret=(v,float(obj[k]),b,float(R[k]),ind,a);self.cache[S]=ret;return ret
 def exact_beta(self,fit):
  _,_,b,_,ix,a=fit;den=self.beta_den;cap=int(self.cf*den) if self.constrained else den
  w=np.minimum(np.floor(b[ix]*den).astype(np.int64),cap);remain=den-int(w.sum());assert remain>=0
  for i in np.argsort(-b[ix],kind='stable'):
   t=min(remain,cap-int(w[i]));w[i]+=t;remain-=t
   if remain==0:break
  assert remain==0 and int(w.sum())==den
  return ix,w
 def update(self,masks):
  fits,_,_=self.state(masks);valid=[f for f in fits if len(f[4])]
  if self.constrained and (len(valid)!=self.p or min(len(f[4])for f in valid)<self.kmin):return
  if not valid:return
  if sum(len(f[4])for f in valid)!=self.n:return
  ri=[max(0,int(round(f[3]*G)))for f in valid];den=self.beta_den;B=np.zeros((len(valid),self.n));dist_upper=[];witnesses=[]
  for j,f in enumerate(valid):
   ix,w=self.exact_beta(f);B[j,ix]=w/den
   zz=self.Dlo[np.ix_(ix,ix)]@w;N=sum(int(x)*int(y)for x,y in zip(w,zz))//2
   high=self.Dhi[:,ix]@w;slack=[max(0,int(t)*den-N-ri[j]*den*den) for t in high];dist_upper.append(slack);witnesses.append({'indices':ix.tolist(),'weights':w.tolist(),'denominator':den})
  # alpha support must belong to its own assigned group (paper model 8–14).
  # Thus use actual group assignment for the rigorous upper, not a reassignment.
  slack_sum=sum(dist_upper[j][int(i)]for j,f in enumerate(valid)for i in f[4]);exact=Fr(sum(ri),G)+self.cf*Fr(slack_sum,G*den*den);u=up(exact)
  if u<self.ub:self.ub=u;self.upper_exact=exact;self.best=(B,np.array(ri,dtype=float)/G,list(masks));self.best_witness=witnesses
 def warm(self):
  rng=np.random.default_rng(0)
  # Warm starts only. If constrained, rebalance using fixed-cardinality assignment.
  for k in ([self.p] if self.constrained else range(1,self.p+1)):
   for r in range(4):
    labels=KMeans(n_clusters=k,n_init=1,random_state=r).fit_predict(self.X)
    if self.kmin:
     one=np.full((self.n,k),1.);one[np.arange(self.n),labels]=0.;labels=assign_minimum(one,self.kmin)
    masks=[sum(1<<int(i)for i in np.flatnonzero(labels==j))for j in range(k)]
    for _ in range(20):
     self.update(masks);fits=[self.fit(s)for s in masks if s];B=np.array([f[2]for f in fits]);R=np.array([f[3]for f in fits]);dt=self.D@B.T-np.einsum('ij,jk,ik->i',B,self.D,B)[None,:]/2-R[None,:];cost=np.maximum(0,dt)
     labels=assign_minimum(cost,self.kmin);new=[sum(1<<int(i)for i in np.flatnonzero(labels==j))for j in range(len(fits))];new=[v for v in new if v]
     if sorted(new)==sorted(masks):break
     masks=new
 def visit(self,masks,remaining,lb):
  # Completed partition must meet minimum cardinality; partial assignments can be pruned
  if self.constrained and sum(max(0,self.kmin-s.bit_count())for s in masks)+(self.p-len(masks))*self.kmin>remaining.bit_count():return
  super().visit(masks,remaining,lb)
 def run(self):
  r=super().run();r['mode']='rbf_guarded';r['sigma']=self.sigma;r['minimum_size']=self.kmin;r['beta_witnesses']=self.best_witness;r['assignment_masks']=[str(x)for x in self.best[2]];return r

def scores(X,T,r):
 D=2*(-np.expm1(-cdist(X,X,'sqeuclidean')/r['sigma']));DT=2*(-np.expm1(-cdist(T,X,'sqeuclidean')/r['sigma']));B=np.array(r['centers']);R=np.array(r['radii']);return (DT@B.T-np.einsum('ij,jk,ik->i',B,D,B)[None,:]/2-R[None,:]).min(axis=1)

if __name__=='__main__':
 from pathlib import Path
 from sklearn.metrics import roc_auc_score
 for name in ['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']:
  d=Path('author_source/RDB/Data_'+name);f=next(d.glob('data_train_*_0.05_1.npy'));X=np.load(f).T;Tfile=next(d.glob('data_test_*_0.05_1.npy'));T=np.load(Tfile).T;y=np.load(str(Tfile).replace('data_test','clust_test'))==-1
  # Fixed preliminary setting, same full input, no test tuning. For practicality kernel bandwidth is median training distance.
  sigma=float(np.median(cdist(X,X,'sqeuclidean')));start=time.perf_counter();s=KernelGuarded(X,.1,2,sigma,limit=8,constrained=True);r=s.run();r.update(dataset=name,n=len(X),C=.1,p=2,origin=str(f),total_elapsed=time.perf_counter()-start,auc=float(roc_auc_score(y,scores(X,T,r))));print(name,r['status'],r['gap'],r['auc'],r['total_elapsed'],flush=True)
  with open('kernel_pilot.jsonl','a')as o:o.write(json.dumps(r)+'\n')
