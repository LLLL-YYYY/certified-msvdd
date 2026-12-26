"""Full constrained published RBF model for p<=3; exhaustive feasible cardinalities, all distinct anchor orientations."""
import numpy as np,math,time,itertools,heapq,json
from fractions import Fraction as Fr
from guarded import Guarded,G,Q,down,sumdown
from occupancy_lower import H,cost_table,profiles,profile_lower
from kernel_guarded import KernelGuarded
from conditional_mass import prepare,cost_options
from ternary_capacity import capacity
from weighted_future import extra_options
from fast_mass import fast_options
from fast_capacity import capacity as fcapacity
from certified_capacity import certified_capacity

def linear_profile_bound(D,ids,weights,U,sizes,C,mass=True,fast=False):
 capfun=certified_capacity if len(sizes)>3 else (fcapacity if fast else capacity)
 n=len(D);k=len(sizes);U=np.asarray(U,int);r=len(U);rs=[s-len(v)for s,v in zip(sizes,ids)];cf=Fr(str(C));cap=int(cf*Q)
 if min(rs)<0 or sum(rs)!=r:return float('inf')
 if r==0:return 0.
 P=np.column_stack([np.zeros(n,np.int64),np.cumsum(np.sort(D[:,U],axis=1),axis=1,dtype=np.int64)]);cost=[];const=0
 for s,ix,t in zip(sizes,ids,rs):
  row=D[:,ix].sum(axis=1,dtype=np.int64)+P[:,t];fac=min(Fr(1),s*cf)*H/(2*s*s*G);a,b=fac.numerator,fac.denominator
  v=(row*a)//b if int(row.max())*a<2**63 else np.array([int(z)*a//b for z in row],np.int64);cost.append(v[U]);const+=int(v[ix].sum())
 best=const+capfun(cost,rs)
 if mass:
  opts=[]
  for ix,w,t in zip(ids,weights,rs):
   prep=prepare(D,ix,U,w);op=fast_options(prep[::2],P[U],t,cap) if fast else [cost_options(prep,P[U],t,cap)[k]for k in [0,2,4]]
   unique={ (v,a.tobytes()):(v,a)for v,a in op};opts.append(list(unique.values()))
  if k<=3:combinations=itertools.product(*opts)
  else:
   # Restricted family of compatible choices, exact allocation per chosen tuple.
   def score(opt,r):
    a,b=opt;return a+sum(sorted(map(int,b))[:r])
   combinations=[tuple(v[0]for v in opts),tuple(v[-1]for v in opts),tuple(max(v,key=lambda u,j=j:score(u,rs[j]))for j,v in enumerate(opts))]
  for v in combinations:best=max(best,sum(t[0]for t in v)+capfun([t[1]for t in v],rs))
 return max(0,down(Fr(best,H)))

class KernelGeneralProfile(KernelGuarded):
 def __init__(self,*a,mass=True,fast=False,**kw):super().__init__(*a,**kw);self.mass=mass;self.fast=fast
 def run(self):
  assert self.p>=2 and self.kmin>0;st=time.perf_counter();self.deadline=st+self.limit;self.warm();n=self.n;A=cost_table(self.Dlo,self.C);i=int(self.D.max(axis=1).argmax());counter=itertools.count();allmask=(1<<n)-1;heap=[];closed=math.inf;rootvals=[];profcalls=0;root_incomplete=False
  for sizes in profiles(n,self.p,self.kmin,False):
   if time.perf_counter()>=self.deadline:root_incomplete=True;break
   lb=max(0,down(Fr(profile_lower(A,sizes),H)))
   for s in set(sizes):
    rem=list(sizes);rem.remove(s);ss=(s,)+tuple(rem);rootvals.append(lb);heapq.heappush(heap,(lb,-1,next(counter),(1<<i,)+(0,)*len(rem),allmask^(1<<i),ss,False))
  while heap and time.perf_counter()<self.deadline:
   lb,nd,_,masks,rem,sizes,done=heapq.heappop(heap);self.nodes+=1
   if lb>=self.ub-self.eps:closed=min(closed,lb);continue
   if not rem:self.update(masks);closed=min(closed,lb);continue
   f,b,_=self.state(masks);lb=max(lb,b);ids=[v[4]for v in f];U=np.array([i for i in range(n)if rem>>i&1],int)
   if not done:
    ww=[self.quant(v[5])for v in f];lb=max(lb,linear_profile_bound(self.Dlo,ids,ww,U,sizes,self.C,self.mass,self.fast));profcalls+=1
    if lb>=self.ub-self.eps:closed=min(closed,lb);continue
    if heap and lb>heap[0][0]+self.eps:heapq.heappush(heap,(lb,nd,next(counter),masks,rem,sizes,True));continue
   ex=[]
   for j,x in enumerate(f):
    if masks[j].bit_count()==sizes[j]:ex.append(np.full(len(U),math.inf));continue
    rest=sumdown(v[0]for k,v in enumerate(f)if k!=j);ex.append(np.nextafter(rest+self.extension(x,U),-np.inf))
   mins=np.min(ex,axis=0);lb=max(lb,float(mins.max()));
   if lb>=self.ub-self.eps:closed=min(closed,lb);continue
   if any(s==0 for s in masks):sel=[i for ix in ids for i in ix];v=int(self.D[np.ix_(U,sel)].min(axis=1).argmax())
   else:v=int(mins.argmax())
   i=int(U[v]);nr=rem^(1<<i);seen=set()
   for j in range(len(sizes)):
    if masks[j].bit_count()==sizes[j]:continue
    if not masks[j] and sizes[j]in seen:continue
    if not masks[j]:seen.add(sizes[j])
    nm=list(masks);nm[j]|=1<<i;bl=max(lb,sumdown([f[k][0]for k in range(len(f))if k!=j]+[self.fit(nm[j])[0]]))
    if bl>=self.ub-self.eps:closed=min(closed,bl)
    else:heapq.heappush(heap,(bl,nd-1,next(counter),tuple(nm),nr,sizes,False))
  L=min(self.ub,closed,heap[0][0]if heap else math.inf,0. if root_incomplete else math.inf);return dict(mode='kernel_general_profile',status='interval_complete'if not heap and not root_incomplete else 'timelimit',root_incomplete=root_incomplete,elapsed=time.perf_counter()-st,nodes=self.nodes,frontier=len(heap),profile_calls=profcalls,root_lower=min(rootvals,default=0.),primal=self.ub,dual=L,gap=(self.ub-L)/max(1e-12,self.ub),centers=self.best[0].tolist(),radii=self.best[1].tolist(),upper_exact_numerator=self.upper_exact.numerator,upper_exact_denominator=self.upper_exact.denominator,minimum_size=self.kmin,beta_witnesses=self.best_witness,assignment_masks=[str(x) for x in self.best[2]],sigma=self.sigma)
