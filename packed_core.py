"""Radius-budget packed subset certificates, exploratory lower bounds for hard p>2 cases.
For any weights w_s>=0, sum w_s<=1, per-point sum w_s*C_s*1(i in S)<=C,
sum w_s*OPT(S,C_s) <= OPT(X,C). Here use exact disjoint groups, equal radius shares.
"""
import numpy as np,math,time,json
from fractions import Fraction
from scipy.spatial.distance import cdist
from guarded import Guarded,down
from core_guarded import run

def packed(X,C,p,limit=12,blocksizes=(12,18,24)):
 t0=time.perf_counter();n=len(X);D=cdist(X,X,'sqeuclidean');results=[];best=0.
 # farthest-first traversal, interleave to distribute geometric modes across blocks
 order=[int(D.max(axis=1).argmax())]
 while len(order)<n:
  a=D[:,order].min(axis=1);a[order]=-1;order.append(int(a.argmax()))
 for size in blocksizes:
  if time.perf_counter()-t0>limit:break
  k=math.ceil(n/size);co=float(Fraction(str(C))*k);assert Fraction(str(co))<=Fraction(str(C))*k
  lbs=[];details=[]
  for b in range(k):
   ids=order[b::k];rem=limit-(time.perf_counter()-t0)
   if rem<.05:break
   r=Guarded(X[ids],co,p,limit=min(rem,2.0)).run();lbs.append(Fraction.from_float(r['dual']));details.append(dict(ids=ids,dual=r['dual'],status=r['status'],C=co))
  # Even incomplete blocks are valid: remaining zero lower, total radius <=1.
  val=max(0.,down(sum(lbs)/k));best=max(best,val);results.append(dict(k=k,nominal_size=size,lower=val,details=details))
 return dict(mode='radius_budget_disjoint',lower=best,elapsed=time.perf_counter()-t0,blocks=results)
if __name__=='__main__':
 from pathlib import Path
 for name in ['synthetic','wine','seeds','heart','ionosphere','segment']:
  d=Path('author_source/Data') if name=='synthetic' else Path('author_source/RDB/Data_'+name);contam=.2 if name=='synthetic' else .05;f=next(d.glob(f'data_train_*_{contam}_1.npy'));X=np.load(f).T
  a=packed(X,.1,3);a.update(dataset=name,contamination=contam,C=.1,p=3,n=len(X),origin=str(f));print(name,a['lower'],a['elapsed'],flush=True)
  with open('packed_results.jsonl','a')as o:o.write(json.dumps(a)+'\n')
