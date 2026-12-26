import random,itertools,json
from fractions import Fraction as Fr
import numpy as np
from exact_oracle import exact_soft
from profile_mass_linear import ProfileLinear
rng=random.Random(27);out=[]
for t in range(16):
 n=5+t%2;C=[Fr(1,4),Fr(1,2),Fr(4,5)][t%3];X=np.array([[rng.randrange(-4,5)/4 for _ in range(2)]for i in range(n)]);D=((X[:,None,:]-X[None,:,:])**2).sum(axis=2);cache={}
 for S in range(1<<n):
  ix=[i for i in range(n)if S>>i&1];cache[S]=exact_soft([[Fr.from_float(float(D[i,j]))for j in ix]for i in ix],C)
 true=min(sum(cache[sum(1<<i for i,l in enumerate(lab)if l==j)]for j in range(3))for lab in itertools.product(range(3),repeat=n));r=ProfileLinear(X,float(C),3,limit=3,fast=True).run();assert Fr.from_float(r['dual'])<=true<=Fr(r['upper_exact_numerator'],r['upper_exact_denominator']),(t,true,r);out.append(dict(t=t,true=str(true),dual=r['dual'],primal=r['primal'],status=r['status']))
print('PASS',len(out));open('linear_profile_fast_oracle.json','w').write(json.dumps(dict(cases=out,contradictions=0),indent=2))
