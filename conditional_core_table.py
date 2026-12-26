"""Conditional core tables: exact dual lower for binary partitions of small core,
ternary min-DP for partial allocation; disjoint radius-budget conditional packing.
All preprocessing counts toward search time."""
import numpy as np,time,math,json
from fractions import Fraction as Fr
from guarded import down,sumdown
from kernel_guarded import KernelGuarded,rbf_grids,scores
from fast_profile_mass import FastProfileMass,Cache

class CoreTable:
 def __init__(self,X,Dlo,Dhi,ix,C,sigma):
  self.ix=list(map(int,ix));m=len(ix);assert 1<=m<=12;core=np.array(ix,int);g=KernelGuarded(X[core],C,2,sigma,constrained=False,grids=(Dlo[np.ix_(core,core)],Dhi[np.ix_(core,core)]));allm=(1<<m)-1;cost=np.zeros(1<<m,float)
  for S in range(1<<m):cost[S]=g.fit(S)[0]
  self.powers=np.array([3**i for i in range(m)],np.int64);T=np.full(3**m,np.inf,float);vals=np.array([sumdown([cost[S],cost[allm^S]])for S in range(1<<m)])
  for S in range(1<<m):code=sum(int(self.powers[j])*(1 if S>>j&1 else 2)for j in range(m));T[code]=vals[S]
  for k in range(m):
   v=T.reshape(-1,3,3**k);v[:,0,:]=np.minimum(v[:,1,:],v[:,2,:])
  self.T=T;self.root=float(T[0]);self.C=C
 def lower(self,masks):
  m0,m1=masks;code=0
  for i,p in zip(self.ix,self.powers):code+=int(p)*(1 if m0>>i&1 else 2 if m1>>i&1 else 0)
  return float(self.T[code])

class CoreTableSolver(FastProfileMass):
 def __init__(self,*a,**kw):super().__init__(*a,**kw);self.primary=[];self.disjoint=[];self.blocks=1;self.priority=[];self.tblcache=Cache(40000);self.buildelapsed=0.;self.rc=0
 def warm(self):
  super().warm();st=time.perf_counter();n=self.n;D=self.D;beta=self.best[0];ix=[]
  for j in range(len(beta)):
   for i in np.argsort(-beta[j],kind='stable')[:3]:
    if int(i)not in ix:ix.append(int(i))
  while len(ix)<min(12,n):
   a=D[:,ix].min(axis=1)if ix else D.max(axis=1);a[ix]=-1;ix.append(int(a.argmax()))
  self.priority=ix[:];self.primary.append(CoreTable(self.X,self.Dlo,self.Dhi,ix,self.C,self.sigma))
  order=[int(D.max(axis=1).argmax())]
  while len(order)<n:
   a=D[:,order].min(axis=1);a[order]=-1;order.append(int(a.argmax()))
  if time.perf_counter()-st<self.limit*.20:self.primary.append(CoreTable(self.X,self.Dlo,self.Dhi,order[:min(11,n)],self.C,self.sigma))
  k=math.ceil(n/8);self.blocks=k;eff=Fr(str(self.C))*k;ce=float(eff)
  if Fr(str(ce))>eff:ce=math.nextafter(ce,-math.inf)
  assert Fr(str(ce))<=eff
  for j in range(k):
   if time.perf_counter()-st>self.limit*.30:break
   I=order[j::k];self.disjoint.append(CoreTable(self.X,self.Dlo,self.Dhi,I,ce,self.sigma))
  self.buildelapsed=time.perf_counter()-st
 def core_lower(self,masks):
  def calc():
   a=max([t.lower(masks)for t in self.primary]+[0.]);b=max(0.,down(Fr.from_float(sumdown(t.lower(masks)for t in self.disjoint))/self.blocks));return max(a,b)
  return self.tblcache.get(masks,calc)
 def bound(self,ids,weights,U,sizes,masks,rem):
  v=self.core_lower(masks);self.rc+=1
  if v>=self.ub-self.eps:return v
  return max(v,super().bound(ids,weights,U,sizes,masks,rem))
 def choose_point(self,U,masks,ids,ex,mins,b):
  for v in self.priority:
   if v in U:return int(np.flatnonzero(U==v)[0])
  if masks[1]==0:return int(self.D[np.ix_(U,ids[0])].min(axis=1).argmax())
  diff=np.abs(ex[0]-ex[1]);diff=np.where(np.isfinite(diff),diff,0);return int(np.argmax(diff+.25*(mins-b)))
 def run(self):
  r=super().run();r['mode']='conditional_core_table';r['core_build_elapsed']=self.buildelapsed;r['conditional_core_calls']=self.rc;r['cores']=[dict(ix=t.ix,C=t.C,root=t.root)for t in self.primary];r['disjoint_cores']=[dict(ix=t.ix,C=t.C,root=t.root)for t in self.disjoint];r['disjoint_count']=self.blocks;return r
if __name__=='__main__':
 from pathlib import Path
 from sklearn.metrics import roc_auc_score
 names=['iris','BCWO','segment']
 for q in map(json.loads,open('kernel_pilot.jsonl')):
  if q['dataset']not in names:continue
  f=Path(q['origin']);X=np.load(f).T;t=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1;st=time.perf_counter();g=rbf_grids(X,q['sigma']);gt=time.perf_counter()-st
  for cls in [FastProfileMass,CoreTableSolver]:
   r=cls(X,q['C'],2,q['sigma'],limit=24,grids=g).run();r.update(dataset=q['dataset'],C=q['C'],n=len(X),p=2,origin=str(f),grid_elapsed=gt,total_elapsed=r['elapsed']+gt,auc=float(roc_auc_score(y,scores(X,T,r))));print(r['dataset'],r['mode'],r['status'],r['gap'],r['total_elapsed'],r.get('core_build_elapsed'),flush=True)
   with open('conditional_core_table_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
