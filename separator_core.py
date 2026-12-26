"""Separator-consistent radius budget on overlapping dual cores.
Two cores A,B, each radius budget 1/2. Private points get 2C;
shared points get C. Use one common binary allocation on A union B.
No changes to full uniform C problem. Tables store rigorous dyadic lower
witnesses; projections and occupancy filtering are combinatorial.
"""
import numpy as np,math,time,json
from fractions import Fraction as Fr
from guarded import G,Q,down
from heterocap_cert import Hetero
from cardinal_core_table import CardinalCore
from kernel_guarded import rbf_grids
from scipy.spatial.distance import cdist

class Separator:
 def __init__(self,X,lo,hi,A,B,C,sigma):
  A=list(dict.fromkeys(map(int,A)));B=list(dict.fromkeys(map(int,B)));I=sorted(set(A)|set(B));assert len(I)<=18 and len(A)<=11 and len(B)<=11
  self.I=I;self.m=len(I);self.mask=sum(1<<i for i in I);self.A=A;self.B=B;self.C=C
  both=set(A)&set(B);self.common=sorted(both);self.powers=np.array([1<<i for i in range(len(I))],np.int64)
  def cost(T):
   q=np.array([1 if i in both else 2 for i in T],np.int64)
   grid=lo[np.ix_(T,T)],hi[np.ix_(T,T)]
   g=Hetero(X[T],C,p=2,sigma=sigma,q=q,grids=grid,total_budget=Fr(str(C))*int(q.sum()))
   full=(1<<len(T))-1;v=np.zeros(1<<len(T))
   for S in range(1<<len(T)):v[S]=g.fit(S)[0]
   return np.maximum(0,np.nextafter(v+v[np.arange(len(v))^full],-np.inf))
  self.ca=cost(A);self.cb=cost(B)
  entries=np.arange(1<<self.m,dtype=np.int64);nA=np.zeros(len(entries),np.int64);nB=nA.copy()
  for j,i in enumerate(A):nA|=((entries>>I.index(i))&1)<<j
  for j,i in enumerate(B):nB|=((entries>>I.index(i))&1)<<j
  self.v=np.maximum(0,np.nextafter(np.nextafter(self.ca[nA]+self.cb[nB],-np.inf)/2,-np.inf))
  self.count=np.array([int(v).bit_count() for v in entries],np.int8)
  self.codes=[entries[self.count==k] for k in range(self.m+1)]
  self.mins=np.array([self.v[c].min() for c in self.codes])
  self.aind=nA;self.bind=nB
 def lower(self,masks,s,n):
  a,b=map(int,masks);outside=((1<<n)-1)^self.mask;na=(a&outside).bit_count();nb=(b&outside).bit_count();rem=outside.bit_count()-na-nb
  l=max(0,s-na-rem);h=min(self.m,s-na)
  if h<l:return math.inf
  ia=sum(1<<j for j,i in enumerate(self.I) if a>>i&1);ib=sum(1<<j for j,i in enumerate(self.I) if b>>i&1)
  if not ia and not ib:return float(self.mins[l:h+1].min())
  l=max(l,ia.bit_count());h=min(h,self.m-ib.bit_count());best=math.inf
  if h<l:return best
  for k in range(l,h+1):
   codes=self.codes[k];sel=codes[((codes&ia)==ia)&((codes&ib)==0)]
   if len(sel):best=min(best,float(self.v[sel].min()))
  return best
 def independent(self,masks):
  a,b=map(int,masks)
  def v(T,c):
   aa=sum(1<<j for j,i in enumerate(T)if a>>i&1);bb=sum(1<<j for j,i in enumerate(T)if b>>i&1);z=np.arange(len(c),dtype=np.int64);return c[((z&aa)==aa)&((z&bb)==0)].min()
  return max(0,down(Fr.from_float(float(v(self.A,self.ca))) /2+Fr.from_float(float(v(self.B,self.cb)))/2))

class SeparatorSolver(CardinalCore):
 def __init__(self,*a,**kw):super().__init__(*a,**kw);self.sep=None;self.sep_calls=0;self.sep_build=0.
 def warm(self):
  super().warm();st=time.perf_counter();n=self.n;D=self.D;B=self.best[0]
  # Mix incumbent's high-mass points and farthest-first geometric diversity.
  ix=[]
  for j in range(2):
   for i in np.argsort(-B[j],kind='stable')[:5]:
    if int(i)not in ix:ix.append(int(i))
  while len(ix)<min(n,16):
   a=D[:,ix].min(axis=1)if ix else D.max(axis=1);a[ix]=-1;ix.append(int(a.argmax()))
  if len(ix)>=8:
   common=ix[:4];A=common+ix[4::2];B=common+ix[5::2]
   self.sep=Separator(self.X,self.Dlo,self.Dhi,A,B,self.C,self.sigma)
   self.priority=list(dict.fromkeys(common+self.priority+ix))
  self.sep_build=time.perf_counter()-st
 def core_lower(self,masks,s):
  v=super().core_lower(masks,s)
  if self.sep is not None:
   self.sep_calls+=1;v=max(v,self.sep.lower(masks,s,self.n))
  return v
 def run(self):
  r=super().run();r.update(mode='separator_core',separator_build=self.sep_build,separator_calls=self.sep_calls,separator=dict(A=self.sep.A,B=self.sep.B,root=float(self.sep.v.min())) if self.sep else None);return r

if __name__=='__main__':
 import sys
 from pathlib import Path
 targets=sys.argv[1:] or ['BCWO','segment','iris']
 for q in map(json.loads,open('kernel_pilot.jsonl')):
  if q['dataset']not in targets:continue
  X=np.load(q['origin']).T;g=rbf_grids(X,q['sigma'])
  for cls in (CardinalCore,SeparatorSolver):
   r=cls(X,q['C'],2,q['sigma'],grids=g,limit=24).run();r.update(dataset=q['dataset'],n=len(X),C=q['C'],p=2,origin=q['origin'],search_budget=24);print(r['dataset'],r['mode'],r['status'],r['gap'],r['elapsed'],flush=True)
   with open('separator_core_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
