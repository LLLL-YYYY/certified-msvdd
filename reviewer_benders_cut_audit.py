"""Independently enumerate membership restrictions and test cut validity."""
from reviewer_benders_baseline import cut_coeff
from guarded import Q,G
from fractions import Fraction as F
import numpy as np,json
rng=np.random.default_rng(20261226);checks=0;strict=0
for trial in range(80):
 n=8;X=rng.integers(-10,11,(n,3));D=np.sum((X[:,None,:]-X[None,:,:])**2,axis=2).astype(np.int64)
 C=F(1,4);w=np.minimum(rng.integers(0,Q//4+1,n),Q//4).astype(np.int64)
 while int(w.sum())>Q:w[np.argmax(w)]//=2
 q,inc=cut_coeff(D,list(range(n)),w)
 for mask in range(1<<n):
  ix=[i for i in range(n)if (mask>>i)&1];m=sum(int(w[i])for i in ix)
  numerator=sum(int(w[i])*int(w[j])*int(D[i,j])for pos,i in enumerate(ix)for j in ix[:pos])
  v=F(numerator,Q*m*G)if m else F(0)
  rhs=F(q)-sum((F(x)for i,x in inc.items()if i not in ix),F(0))
  assert rhs<=v,(trial,mask,rhs,v)
  checks+=1;strict+=rhs>0
print(checks,strict)
open('reviewer_benders_cut_audit.json','w').write(json.dumps(dict(cases=80,restrictions=checks,positive_cuts=strict,contradictions=0)))
