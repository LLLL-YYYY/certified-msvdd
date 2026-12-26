"""Exact rational verification of fixed-group admission lower formula.
A uniform capped witness is feasible in each old group. Enumerate the
independent KKT soft-ball optima before and after admitting each query.
"""
import json,random
from fractions import Fraction as F
from exact_oracle import exact_soft
rng=random.Random(20261226);checks=0;positive=0
for k in range(100):
 n=3+k%2;C=F(1,2) if k%2==0 else F(2,5)
 X=[[F(rng.randrange(-8,9),4)for d in range(2)]for i in range(n)]
 D=lambda A:[[sum((x-y)**2 for x,y in zip(a,b))for b in A]for a in A]
 base=exact_soft(D(X),C);beta=[F(1,n)]*n;V=sum(beta[i]*beta[j]*D(X)[i][j]for i in range(n)for j in range(i))
 for q in [[F(rng.randrange(-16,17),4)for d in range(2)]for j in range(4)]:
  S=sum(beta[i]*sum((x-y)**2 for x,y in zip(X[i],q))for i in range(n))
  cand={F(0),C}
  if S>V:cand.add(max(F(0),min(C,(S-2*V)/(2*(S-V)))))
  z=max((1-b)**2*V+b*(1-b)*S for b in cand)
  L=max(F(0),z-base);true=exact_soft(D(X+[q]),C)-base
  assert L<=true,(k,L,true)
  checks+=1;positive+=L>0
json.dump(dict(cases=100,checked_queries=checks,positive_bounds=positive,contradictions=0),open('reviewer_admission_oracle.json','w'))
print(checks,positive)
