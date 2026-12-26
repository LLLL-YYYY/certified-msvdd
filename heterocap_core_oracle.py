import random,itertools,json
from fractions import Fraction as Fr
import numpy as np
from heterocap_oracle import exact_soft
from heterocap_cert import Hetero
from heterocap_core import full_upper
from guarded import G
rng=random.Random(516);out=[]
for z in range(12):
 n=6;C=Fr(2,5);X=np.array([[rng.randrange(-4,5)/4 for _ in range(2)]for i in range(n)]);q=np.array([rng.randrange(1,10)for _ in range(n)]);D=((X[:,None,:]-X[None,:,:])**2).sum(axis=2);grid=(D*G).astype(np.int64);g=Hetero(X,float(C),2,q=q,limit=2,grids=(grid,grid),D=D);cache={}
 for S in range(1<<n):
  ix=[i for i in range(n)if S>>i&1];cache[S]=exact_soft([[Fr.from_float(float(D[i,j]))for j in ix]for i in ix],[g.cf[i]for i in ix])
 truth=min(cache[S]+cache[((1<<n)-1)^S]for S in range(1<<n));ix=np.array(rng.sample(range(n),4));b=g.B*int(q[ix].sum())/g.qsum;sub=Hetero(X[ix],float(C),2,q=q[ix],limit=2,grids=(grid[np.ix_(ix,ix)],grid[np.ix_(ix,ix)]),D=D[np.ix_(ix,ix)],total_budget=b);assert sub.cf==[g.cf[i]for i in ix];r=sub.run();u,*_=full_upper(g,ix,r);assert Fr.from_float(r['dual'])<=truth<=u;(out.append(dict(z=z,lower=r['dual'],exact=str(truth),upper=str(u))))
print('PASS',len(out));open('heterocap_core_oracle.json','w').write(json.dumps(dict(cases=out,contradictions=0),indent=2))
