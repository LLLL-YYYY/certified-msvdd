import random,itertools,json
from fractions import Fraction as Fr
import numpy as np
from exact_oracle import exact_soft
from witness_pair_lp import WitnessPair,witness
from occupancy_lower import profiles
from guarded import G,Q
rng=random.Random(20261230);checks=0;cases=[]
for t in range(12):
 n=6+t%2;p=2+t%2;C=Fr(1,2)if t%2 else Fr(1,3);X=np.array([[rng.randrange(-4,5)/4 for _ in range(2)]for i in range(n)]);D=((X[:,None,:]-X[None,:,:])**2).sum(axis=2);grid=(D*G).astype(np.int64);cache={};pool=[]
 for m in range(1<<n):
  ix=[i for i in range(n)if m>>i&1];cache[m]=exact_soft([[Fr.from_float(float(D[i,j]))for j in ix]for i in ix],C)
 for j in range(5):
  ix=np.array(rng.sample(range(n),rng.randrange(2,n+1)));pool.append(witness(D,ix,float(C)))
 M=WitnessPair(grid,C,k=1,witnesses=pool)
 for ss in profiles(n,p,1,False):
  true=min(sum(cache[sum(1<<i for i,v in enumerate(lab)if v==j)]for j in range(p))for lab in itertools.product(range(p),repeat=n)if tuple(lab.count(j)for j in range(p))==ss);v,cert,_=M.solve_w(ss,limit=3);assert cert['status']==0 and Fr.from_float(v)<=true,(t,ss,v,true);checks+=1;cases.append(dict(case=t,sizes=ss,exact=str(true),lower=v))
print('PASS',checks);open('witness_pair_oracle.json','w').write(json.dumps(dict(checks=checks,contradictions=0,cases=cases),indent=2))
