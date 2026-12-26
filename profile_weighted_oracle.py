import random,itertools,math,json
from fractions import Fraction as Fr
import numpy as np
from exact_oracle import exact_soft
from profile_mass_kernel import ProfileMass,profile_bounds
from guarded import G
rng=random.Random(42);cases=[]
for t in range(20):
 n=6+t%2;C=Fr('0.5')if t%2 else Fr('0.4');kmin=math.ceil(1/C);X=np.array([[rng.randrange(-5,6)/4 for _ in range(2)]for i in range(n)]);D=(((X[:,None,:]-X[None,:,:])**2).sum(axis=2)*G).astype(np.int64);cache={}
 for S in range(1<<n):
  ix=[i for i in range(n)if S>>i&1];cache[S]=exact_soft([[Fr(int(D[i,j]),G)for j in ix]for i in ix],C)
 vals={S:cache[S]+cache[((1<<n)-1)^S]for S in range(1<<n)if S.bit_count()>=kmin and n-S.bit_count()>=kmin};k=ProfileMass(X,float(C),2,1.,limit=2,grids=(D,D),weighted=True);k.D=D/G;r=k.run();true=min(vals.values());assert Fr.from_float(r['dual'])<=true<=Fr(r['upper_exact_numerator'],r['upper_exact_denominator']),(r,true);cases.append(dict(case=t,exact=str(true),lower=r['dual'],upper=r['primal'],status=r['status']))
print('PASS',len(cases));open('profile_weighted_oracle.json','w').write(json.dumps(dict(cases=cases,contradictions=0),indent=2))
