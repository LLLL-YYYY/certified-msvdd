"""Profile-free cardinality completion for p>=2. Exact capacity oracle
certifies the assignment optimum even when a floating solver proposes it.
Unassigned original observations are retained in every projected node."""
import numpy as np,time,heapq,itertools,math,json
from fractions import Fraction as Fr
from guarded import G,Q,down,sumdown
from occupancy_lower import H
from fast_capacity import capacity as fast_capacity
from certified_capacity import certified_capacity
from kernel_guarded import KernelGuarded,assign_minimum

def general_pad(D,ids,fs,k,cache=None):
 n=len(D);allids={int(i)for v in ids for i in v};key=sum(1<<i for i in allids)
 if cache is not None and key in cache:U,P=cache[key]
 else:
  U=np.array([i for i in range(n)if i not in allids],int)
  P=np.column_stack([np.zeros(len(U),np.int64),np.cumsum(np.sort(D[np.ix_(U,U)],axis=1)[:,:min(k,len(U))],axis=1,dtype=np.int64)])
  if cache is not None:cache[key]=(U,P)
 r=[max(0,k-len(v))for v in ids]
 if sum(r)>len(U):return math.inf
 deficient=[j for j,t in enumerate(r)if t]
 if not deficient:return sumdown(fs)
 if len(deficient)==1 and r[deficient[0]]==2:
  j=deficient[0];ix=ids[j];cross=D[np.ix_(U,ix)].sum(axis=1,dtype=np.int64);internal=int(D[np.ix_(ix,ix)].sum(dtype=np.int64))//2
  v=D[np.ix_(U,U)]+cross[:,None]+cross[None,:];np.fill_diagonal(v,np.iinfo(np.int64).max)
  return max(0,down(Fr(internal+int(v.min()),k*k*G)+sum(Fr.from_float(f)for h,f in enumerate(fs)if h!=j)))
 base=0;rows=[];sizes=[];den=2*k*k*G
 for j,(ix,f,rr)in enumerate(zip(ids,fs,r)):
  if not rr:base+=int(Fr.from_float(f)*H);continue
  cross=D[np.ix_(U,ix)].sum(axis=1,dtype=np.int64);internal=int(D[np.ix_(ix,ix)].sum(dtype=np.int64));base+=internal*H//den
  z=2*cross+P[:,rr];assert int(z.max(initial=0))*H<2**63;rows.append(z*H//den);sizes.append(rr)
 rows.append(np.zeros(len(U),np.int64));sizes.append(len(U)-sum(r))
 v=base+(fast_capacity(rows,sizes)if len(sizes)<=3 else certified_capacity(rows,sizes))
 return max(0,down(Fr(v,H)))

def projected(g,I,limit):
 st=time.perf_counter();cnt=itertools.count();p=g.p;cmask=sum(1<<i for i in I);anchor=I[0];Q=[(0.,-1,next(cnt),(1<<anchor,)+(0,)*(p-1),cmask^(1<<anchor),False)];closed=math.inf;nodes=0;leaves=0;calls=0;cache={};prefix={};minleaf=None;minleafv=math.inf
 def bound(masks):
  key=tuple(sorted(masks))
  if key in cache:return cache[key]
  fs=[g.fit(s)for s in masks];ids=[f[4]for f in fs];v=max(sumdown(f[0]for f in fs),general_pad(g.Dlo,ids,[f[0]for f in fs],g.kmin,prefix));cache[key]=v;return v
 while Q and time.perf_counter()-st<limit:
  lb,nd,_,masks,rem,done=heapq.heappop(Q);nodes+=1
  if lb>=g.ub-g.eps:closed=min(closed,lb);continue
  if not done:
   lb=max(lb,bound(masks));calls+=1
   if lb>=g.ub-g.eps:closed=min(closed,lb);continue
   if Q and lb>Q[0][0]+g.eps:heapq.heappush(Q,(lb,nd,next(cnt),masks,rem,True));continue
  if not rem:
   closed=min(closed,lb);leaves+=1
   if lb<minleafv:minleafv=lb;minleaf=masks
   if len(I)==g.n:g.update(masks)
   continue
  i=next(i for i in I if rem>>i&1);nr=rem^(1<<i);empty=False
  for j in range(p):
   if not masks[j]:
    if empty:continue
    empty=True
   nm=list(masks);nm[j]|=1<<i;u=tuple(nm);v=max(lb,sumdown(g.fit(s)[0]for s in u))
   if v>=g.ub-g.eps:closed=min(closed,v)
   else:heapq.heappush(Q,(v,nd-1,next(cnt),u,nr,False))
 return dict(nodes=nodes,calls=calls,leaves=leaves,frontier=len(Q),dual=min(g.ub,closed,Q[0][0]if Q else math.inf),elapsed=time.perf_counter()-st,core=I,minimum_leaf_masks=[str(x)for x in minleaf]if minleaf else None,status='complete_projection'if not Q else 'timelimit')

class GeneralPadded:
 def __init__(self,X,C,p,sigma,limit=8,grids=None):
  self.g=KernelGuarded(X,C,p,sigma,limit=limit,grids=grids);self.limit=limit
 def run(self):
  st=time.perf_counter();g=self.g;g.warm();n=g.n;D=g.D;ix=[];p=g.p
  rank=[np.argsort(-g.best[0][j],kind='stable')for j in range(p)]
  for j in range(4):
   for k in range(p):
    i=int(rank[k][j])
    if i not in ix:ix.append(i)
  while len(ix)<min(n,max(16,p*4)):
   v=D[:,ix].min(axis=1);v[ix]=-1;ix.append(int(v.argmax()))
  lo=0.;logs=[]
  while time.perf_counter()-st<self.limit:
   rem=self.limit-(time.perf_counter()-st)
   if rem<.05:break
   r=projected(g,ix.copy(),min(rem,max(.5,self.limit*.28)));lo=max(lo,r['dual']);logs.append(r)
   if g.ub-lo<=g.eps or len(ix)==n:break
   cand=[];masks=r.get('minimum_leaf_masks')
   if masks:
    fs=[g.fit(int(s))for s in masks if int(s)];B=np.array([f[2]for f in fs]);R=np.array([f[3]for f in fs]);margin=D@B.T-np.einsum('ij,jk,ik->i',B,D,B)[None,:]/2-R[None,:]
    v=margin.min(axis=1);v[ix]=-np.inf;cand.extend(int(i)for i in np.argsort(-v,kind='stable')if int(i)not in ix)
    if len(fs)==p:
     lab=assign_minimum(np.maximum(0,margin),g.kmin)
     for _ in range(6):
      if time.perf_counter()-st>self.limit:break
      full=[sum(1<<int(i)for i in np.flatnonzero(lab==j))for j in range(p)];g.update(full);f=[g.fit(s)for s in full];B=np.array([x[2]for x in f]);R=np.array([x[3]for x in f]);v=D@B.T-np.einsum('ij,jk,ik->i',B,D,B)[None,:]/2-R[None,:];new=assign_minimum(np.maximum(0,v),g.kmin)
      if np.array_equal(new,lab):break
      lab=new
   for j in range(p):
    i=next((int(i)for i in np.argsort(-g.best[0][j],kind='stable')if i not in ix and g.best[0][j,i]>0),None)
    if i is not None:ix.append(i)
   for i in cand:
    if i not in ix:ix.append(i)
    if len(ix)>=len(r['core'])+p:break
   while len(ix)<min(n,len(r['core'])+p):
    a=D[:,ix].min(axis=1);a[ix]=-1;ix.append(int(a.argmax()))
  return dict(mode='general_padded_projection',primal=g.ub,dual=lo,gap=(g.ub-lo)/max(g.ub,1e-15),status='interval_complete'if g.ub-lo<=g.eps else 'timelimit',elapsed=time.perf_counter()-st,logs=logs,assignment_masks=[str(s)for s in g.best[2]],beta_witnesses=g.best_witness,radii=g.best[1].tolist(),centers=g.best[0].tolist(),upper_exact_numerator=g.upper_exact.numerator,upper_exact_denominator=g.upper_exact.denominator,minimum_size=g.kmin,sigma=g.sigma)
