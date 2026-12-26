"""Independent Fraction enumeration of all KKT active sets of soft-ball subproblems
and all labelled partitions (up to p); no floating point in oracle.
"""
from fractions import Fraction as F
import itertools,random,json,time
import numpy as np
from guarded import Guarded

def lin(A,b):
 A=[list(map(F,r))+[F(t)] for r,t in zip(A,b)];n=len(A)
 for j in range(n):
  i=next((i for i in range(j,n) if A[i][j]),None)
  if i is None:return None
  A[i],A[j]=A[j],A[i];a=A[j][j];A[j]=[v/a for v in A[j]]
  for i in range(n):
   if i!=j:
    a=A[i][j]
    if a:A[i]=[u-a*v for u,v in zip(A[i],A[j])]
 return [r[-1] for r in A]

def exact_soft(D,C):
 s=len(D)
 if s<2:return F(0)
 m=min(F(1),s*C)
 def calc(a):return sum(a[i]*a[j]*D[i][j] for i in range(s) for j in range(i))/m
 if m==s*C:return calc([C]*s)
 for state in itertools.product(range(3),repeat=s):
  upper=[i for i,t in enumerate(state) if t==2];free=[i for i,t in enumerate(state) if t==1];r=m-C*len(upper)
  if r<0 or r>C*len(free):continue
  a=[C if i in upper else F(0) for i in range(s)]
  if free:
   A=[[F(D[i][j]) for j in free]+[-F(1)] for i in free]+[[F(1)]*len(free)+[F(0)]];rhs=[-sum(C*D[i][j] for j in upper) for i in free]+[r];sol=lin(A,rhs)
   if sol is None:continue
   if any(v<0 or v>C for v in sol[:-1]):continue
   for i,v in zip(free,sol[:-1]):a[i]=v
   lam=sol[-1]
  elif r!=0:continue
  g=[sum(D[i][j]*a[j] for j in range(s)) for i in range(s)]
  if not free:
   # existence of Lagrange multiplier between bound gradients
   lows=[g[i] for i in range(s) if state[i]==0];ups=[g[i] for i in upper];lam=max(lows,default=min(ups))
  if any(g[i]>lam for i in range(s) if state[i]==0) or any(g[i]<lam for i in upper):continue
  return calc(a)
 raise RuntimeError('no exact KKT witness')

def run():
 rng=random.Random(20261225);out=[];partitions=0;sets=0;checks=0
 for t in range(24):
  n=5+t%2;d=1+t%3;p=2+t%2;C=[F(1,10),F(3,10),F(2,5),F(4,5)][t%4];x=[[F(rng.randrange(-4,5),4) for _ in range(d)] for i in range(n)];D=[[sum((u-v)**2 for u,v in zip(xi,xj))for xj in x]for xi in x];cache={0:F(0)}
  for S in range(1,2**n):
   ix=[i for i in range(n) if S>>i&1];cache[S]=exact_soft([[D[i][j] for j in ix]for i in ix],C);sets+=1
  best=None
  for lab in itertools.product(range(p),repeat=n):
   masks=[sum((1<<i) for i in range(n) if lab[i]==j)for j in range(p)];val=sum(cache[s] for s in masks);best=val if best is None or val<best else best;partitions+=1
  guard=Guarded(np.array(x,dtype=float),float(C),p,limit=10);r=guard.run()
  exact_upper=F(r['upper_exact_numerator'],r['upper_exact_denominator']);assert F.from_float(r['dual'])<=best<=exact_upper,(t,r,best)
  for S in range(1,2**n):
   fit=guard.fit(S);assert F.from_float(fit[0])<=cache[S],(t,S,fit[0],cache[S]);checks+=1
   inds=np.array([i for i in range(n)if not S>>i&1],dtype=int)
   for i,lb in zip(inds,guard.extension(fit,inds)):
    assert F.from_float(float(lb))<=cache[S|1<<int(i)],(t,S,i,lb,cache[S|1<<int(i)]);checks+=1
  out.append(dict(case=t,n=n,d=d,p=p,C=str(C),exact=str(best),dual=r['dual'],primal=r['primal'],gap=r['gap']))
  print(t,str(best),r['dual'],r['primal'],flush=True)
 print('PASS',len(out),sets,partitions,checks)
 open('exact_oracle.json','w').write(json.dumps(dict(cases=out,unique_subsets=sets,labelled_partitions=partitions,lower_bound_checks=checks,violations=0),indent=2))
if __name__=='__main__':run()
