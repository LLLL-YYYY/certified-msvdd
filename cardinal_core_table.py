"""Cardinality-coupled conditional core table: retain exact within-core occupancy
as a dimension in ternary table; combine disjoint radius-budget cores by exact
min-plus over total profile occupancy. Use outward-rounded lower arithmetic.
No target objective changes, core minimum-size restriction relaxed only for LB."""
import numpy as np,time,math,json
from fractions import Fraction as Fr
from guarded import down,sumdown
from kernel_guarded import KernelGuarded,rbf_grids,scores
from conditional_core_table import CoreTableSolver
from fast_profile_mass import FastProfileMass,Cache
class CountTable:
 def __init__(self,X,Dlo,Dhi,ix,C,sigma):
  self.ix=list(map(int,ix));self.mask=sum(1<<i for i in self.ix);m=len(ix);assert 1<=m<=11;self.m=m;core=np.array(ix,int);g=KernelGuarded(X[core],C,2,sigma,constrained=False,grids=(Dlo[np.ix_(core,core)],Dhi[np.ix_(core,core)]));allm=(1<<m)-1;cost=np.zeros(1<<m,float)
  for S in range(1<<m):cost[S]=g.fit(S)[0]
  self.powers=np.array([3**i for i in range(m)],np.int64);T=np.full((m+1,3**m),np.inf,float)
  for S in range(1<<m):code=sum(int(self.powers[j])*(1 if S>>j&1 else 2)for j in range(m));T[S.bit_count(),code]=sumdown([cost[S],cost[allm^S]])
  for k in range(m):
   v=T.reshape(m+1,-1,3,3**k);v[:,:,0,:]=np.minimum(v[:,:,1,:],v[:,:,2,:])
  self.T=T;self.root=float(T[:,0].min());self.C=C
 def vector(self,masks):
  a,b=masks;code=0
  for i,p in zip(self.ix,self.powers):code+=int(p)*(1 if a>>i&1 else 2 if b>>i&1 else 0)
  return self.T[:,code]
 def lower(self,masks,s,n):
  a,b=masks;outside=(((1<<n)-1)^self.mask);na=(a&outside).bit_count();nb=(b&outside).bit_count();remaining=outside.bit_count()-na-nb;lo=max(0,s-na-remaining);hi=min(self.m,s-na)
  if hi<lo:return math.inf
  return float(self.vector(masks)[lo:hi+1].min())

def packed_count(tables,masks,s,n,k):
 # A valid disjoint packing with weight 1/k; missing/unconstructed points' costs
 # are zero but their residual feasible group count interval is retained.
 dp=np.array([0.]);covered=0
 for t in tables:
  assert not covered&t.mask;covered|=t.mask;v=t.vector(masks)/k;v=np.nextafter(v,-np.inf,where=np.isfinite(v),out=v.copy());v=np.maximum(0,v)
  q=np.full(min(s,len(dp)-1+t.m)+1,np.inf)
  for j,a in enumerate(v):
   if not np.isfinite(a)or j>=len(q):continue
   l=min(len(dp),len(q)-j);q[j:j+l]=np.minimum(q[j:j+l],np.nextafter(dp[:l]+a,-np.inf))
  dp=np.maximum(0,q)
 outside=((1<<n)-1)^covered;na=(masks[0]&outside).bit_count();nb=(masks[1]&outside).bit_count();rem=outside.bit_count()-na-nb;lo=max(0,s-na-rem);hi=min(len(dp)-1,s-na)
 if hi<lo:return math.inf
 return float(dp[lo:hi+1].min())

class CardinalCore(FastProfileMass):
 def __init__(self,*a,adaptive_ix=None,**kw):super().__init__(*a,**kw);self.primary=[];self.disjoint=[];self.blocks=1;self.priority=[];self.tblcache=Cache(40000);self.buildelapsed=0.;self.rc=0;self.adaptive_ix=adaptive_ix
 def warm(self):
  super().warm();st=time.perf_counter();n=self.n;D=self.D;beta=self.best[0];ix=[]
  for j in range(len(beta)):
   for i in np.argsort(-beta[j],kind='stable')[:3]:
    if int(i)not in ix:ix.append(int(i))
  while len(ix)<min(11,n):
   a=D[:,ix].min(axis=1)if ix else D.max(axis=1);a[ix]=-1;ix.append(int(a.argmax()))
  self.priority=list(dict.fromkeys(ix+(self.adaptive_ix or [])));self.primary.append(CountTable(self.X,self.Dlo,self.Dhi,ix,self.C,self.sigma))
  order=[int(D.max(axis=1).argmax())]
  while len(order)<n:
   a=D[:,order].min(axis=1);a[order]=-1;order.append(int(a.argmax()))
  if self.adaptive_ix and time.perf_counter()-st<self.limit*.14:
   # New fixed core with last added violations, different from farthest anchor core.
   alt=list(dict.fromkeys(self.adaptive_ix[-11:]));self.primary.append(CountTable(self.X,self.Dlo,self.Dhi,alt,self.C,self.sigma))
  k=math.ceil(n/8);self.blocks=k;eff=Fr(str(self.C))*k;ce=float(eff)
  if Fr(str(ce))>eff:ce=math.nextafter(ce,-math.inf)
  assert Fr(str(ce))<=eff
  for j in range(k):
   if time.perf_counter()-st>self.limit*.30:break
   I=order[j::k];self.disjoint.append(CountTable(self.X,self.Dlo,self.Dhi,I,ce,self.sigma))
  self.buildelapsed=time.perf_counter()-st
 def core_lower(self,masks,s):
  def calc():
   a=max([t.lower(masks,s,self.n)for t in self.primary]+[0.]);b=packed_count(self.disjoint,masks,s,self.n,self.blocks);return max(a,b)
  return self.tblcache.get((masks,s),calc)
 def bound(self,ids,weights,U,sizes,masks,rem):
  v=self.core_lower(masks,sizes[0]);self.rc+=1
  if v>=self.ub-self.eps:return v
  return max(v,super().bound(ids,weights,U,sizes,masks,rem))
 def choose_point(self,U,masks,ids,ex,mins,b):
  for v in self.priority:
   if v in U:return int(np.flatnonzero(U==v)[0])
  if masks[1]==0:return int(self.D[np.ix_(U,ids[0])].min(axis=1).argmax())
  diff=np.abs(ex[0]-ex[1]);diff=np.where(np.isfinite(diff),diff,0);return int(np.argmax(diff+.25*(mins-b)))
 def run(self):
  r=super().run();r['mode']='cardinal_core_table';r['core_build_elapsed']=self.buildelapsed;r['conditional_core_calls']=self.rc;r['cores']=[dict(ix=t.ix,C=t.C,root=t.root)for t in self.primary];r['disjoint_cores']=[dict(ix=t.ix,C=t.C,root=t.root)for t in self.disjoint];r['disjoint_count']=self.blocks;return r
if __name__=='__main__':
 from pathlib import Path
 from sklearn.metrics import roc_auc_score
 adaptive={r['dataset']:r['iterations'][-1]['core']for r in map(json.loads,open('kernel_adaptive_core_results.jsonl'))};names=['BCWO','segment','iris']
 for q in map(json.loads,open('kernel_pilot.jsonl')):
  if q['dataset']not in names:continue
  f=Path(q['origin']);X=np.load(f).T;t=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1;st=time.perf_counter();g=rbf_grids(X,q['sigma']);gt=time.perf_counter()-st;r=CardinalCore(X,q['C'],2,q['sigma'],limit=24,grids=g,adaptive_ix=adaptive.get(q['dataset'])).run();r.update(dataset=q['dataset'],C=q['C'],n=len(X),p=2,origin=str(f),grid_elapsed=gt,total_elapsed=r['elapsed']+gt,auc=float(roc_auc_score(y,scores(X,T,r))));print(r['dataset'],r['status'],r['gap'],r['total_elapsed'],r['core_build_elapsed'],flush=True)
  with open('cardinal_core_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
