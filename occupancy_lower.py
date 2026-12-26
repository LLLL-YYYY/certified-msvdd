"""Uniform-dual row occupancy lower certificate. Exact integer capacity relaxation.
For a group of size s, uniform dual mass min(1,s*C) proves
F(S)>=mass/(2*s^2) sum_i sum_{j in S,j!=i} D_ij.
Row-wise min distances are optimistic; fixed size profiles retain capacity.
"""
from fractions import Fraction as Fr
import numpy as np,math,time,json,itertools
from guarded import G,down
H=2**30

def cost_table(Dlo,C):
 n=len(Dlo);ss=np.sort(Dlo,axis=1);pref=np.cumsum(ss,axis=1,dtype=np.int64);A=np.zeros((n,n+1),dtype=np.int64);C=Fr(str(C))
 # zero diagonal guarantees one zero sorted first, ties safe.
 for s in range(2,n+1):
  fac=min(Fr(1),s*C)*H/(2*s*s*G);x=pref[:,s-1];a,b=fac.numerator,fac.denominator
  if a*int(x.max())<2**63:A[:,s]=(x*a)//b
  else:A[:,s]=[int(v)*a//b for v in x]
 return A

def binary(ca,cb,n_a):
 diff=ca-cb
 if n_a==0:return int(cb.sum())
 if n_a==len(ca):return int(ca.sum())
 return int(cb.sum()+np.partition(diff,n_a-1)[:n_a].sum())

def profile_lower(A,sizes):
 if len(sizes)==1:return int(A[:,sizes[0]].sum())
 if len(sizes)==2:return binary(A[:,sizes[0]],A[:,sizes[1]],sizes[0])
 # For any singled-out group j, aggregate all other groups into an unconstrained
 # complementary class with optimistic row-wise min. Take max of valid bounds.
 costs=[A[:,s]for s in sizes];return max(binary(costs[j],np.min([v for i,v in enumerate(costs)if i!=j],axis=0),sizes[j])for j in range(len(sizes)))

def profiles(n,p,kmin,atmost=False):
 def rec(rem,k,lo):
  if k==1:
   if rem>=lo:yield (rem,)
   return
  for s in range(lo,rem//k+1):
   for rest in rec(rem-s,k-1,s):yield (s,)+rest
 for k in(range(1,p+1)if atmost else [p]):yield from rec(n,k,kmin)

def root_lower(Dlo,C,p,kmin=1,atmost=True):
 A=cost_table(Dlo,C);best=None;arg=None;count=0
 for sizes in profiles(len(Dlo),p,kmin,atmost):
  v=profile_lower(A,sizes);count+=1
  if best is None or v<best:best=v;arg=sizes
 if best is None:raise ValueError('infeasible size profile')
 return max(0,down(Fr(best,H))),dict(profile=list(arg),count=count,numerator=best,denominator=H)

if __name__=='__main__':
 from pathlib import Path
 from scipy.spatial.distance import cdist
 from kernel_guarded import rbf_grids
 rows=[json.loads(x)for x in open('kernel_pilot.jsonl')]
 for r in rows:
  X=np.load(r['origin']).T;t=time.perf_counter();Dlo,Dhi=rbf_grids(X,r['sigma']);lb,wi=root_lower(Dlo,r['C'],r['p'],r['minimum_size'],False);z=dict(dataset=r['dataset'],old=r['dual'],lower=lb,primal=r['primal'],gap=(r['primal']-max(lb,r['dual']))/r['primal'],elapsed=time.perf_counter()-t,witness=wi);print(z,flush=True)
  with open('occupancy_results.jsonl','a')as o:o.write(json.dumps(z)+'\n')
