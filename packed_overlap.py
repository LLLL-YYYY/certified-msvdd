"""Overlap-certificate selection: optimize weights, then construct exact feasible packing.
No confidence in floating LP feasibility is needed. Each subset lower bound is standalone.
"""
import time,math,json
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from guarded import Guarded,down
from pathlib import Path
W=2**24

def pack(n,C,records):
 if not records:return 0.,[],Fr(0)
 C=Fr(str(C)); m=len(records);A=np.zeros((n+1,m));A[0]=1
 for j,r in enumerate(records):A[1+np.array(r['ids']),j]=float(Fr(str(r['C']))/C)
 b=np.ones(n+1);cost=np.array([r['dual'] for r in records]);sol=linprog(-cost,A_ub=A,b_ub=b,bounds=(0,None),method='highs');
 if not sol.success:return 0.,[],Fr(0)
 w=np.maximum(0,np.floor(sol.x*W)).astype(np.int64);coeff=[Fr(str(r['C'])) for r in records]
 def check(w):
  wr=sum(int(u) for u in w);per=[Fr(0)]*n
  for r,c,u in zip(records,coeff,w):
   if not u:continue
   for i in r['ids']:per[i]+=int(u)*c
  return wr,per
 wr,per=check(w);scale=min(Fr(1),Fr(W,max(1,wr)),min((C*W/x for x in per if x>0),default=Fr(1)))
 if scale<1:w=np.array([int(int(x)*scale)for x in w],dtype=np.int64)
 wr,per=check(w);assert wr<=W and max(per,default=Fr(0))<=C*W
 exact=sum(Fr.from_float(float(r['dual']))*int(u)/W for r,u in zip(records,w));return max(0.,down(exact)),[(j,int(u))for j,u in enumerate(w)if u],exact

def collect(X,C,p,limit=12,seed=0):
 t0=time.perf_counter();n=len(X);D=cdist(X,X,'sqeuclidean');records=[];rng=np.random.default_rng(seed)
 # Original disjoint radius budgets (same C_eff) + mixed overlapping partitions,
 # including spatially diversified and random groups. All selection uses X only.
 order=[int(D.max(axis=1).argmax())]
 while len(order)<n:
  a=D[:,order].min(axis=1);a[order]=-1;order.append(int(a.argmax()))
 plans=[]
 for size in [18,12,24]:
  k=math.ceil(n/size);ce=float(Fr(str(C))*k)
  for rp in [np.array(order),rng.permutation(n),rng.permutation(n)]:
   for b in range(k):plans.append((tuple(sorted(map(int,rp[b::k]))),ce))
 # Diverse cores around individual points, in farthest-first order, with finite cap
 # multipliers chosen a priori. Each candidate is independent, even if overlapping.
 for i in order[:min(n,12)]:
  ix=tuple(sorted(map(int,np.argsort(-D[i],kind='stable')[:min(n,16)])))
  plans.append((ix,float(Fr(str(C))*2)))
 seen=set()
 for ids,ce in plans:
  if (ids,ce) in seen:continue
  seen.add((ids,ce));rem=limit-(time.perf_counter()-t0)
  if rem<.10:break
  r=Guarded(X[np.array(ids)],ce,p,limit=min(rem,.75)).run();records.append(dict(ids=list(ids),C=ce,dual=r['dual'],primal=r['primal'],status=r['status'],nodes=r['nodes'],elapsed=r['elapsed']))
 val,w,ex=pack(n,C,records);return dict(mode='overlap_radius_budget',lower=val,weights=w,weight_den=W,exact=[ex.numerator,ex.denominator],records=records,elapsed=time.perf_counter()-t0)

if __name__=='__main__':
 for name in ['synthetic','wine','seeds','heart','ionosphere','segment']:
  d=Path('author_source/Data')if name=='synthetic'else Path('author_source/RDB/Data_'+name);cont=.2 if name=='synthetic'else .05;f=next(d.glob(f'data_train_*_{cont}_1.npy'));X=np.load(f).T
  r=collect(X,.1,3,limit=8);r.update(dataset=name,C=.1,p=3,n=len(X),contamination=cont,origin=str(f));print(name,r['lower'],len(r['records']),len(r['weights']),r['elapsed'],flush=True)
  with open('overlap_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
