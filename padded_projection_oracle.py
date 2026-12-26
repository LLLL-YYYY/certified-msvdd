from padded_projection import padded
from exact_oracle import exact_soft
from guarded import G
from fractions import Fraction as F
import numpy as np,itertools,random,json,math
r=random.Random(20261226);checks=0;strict=0
for t in range(16):
 n=7+t%2;k=2+t%2;C=F(1,k);X=np.array([[r.randrange(-4,5)/4 for _ in range(2)]for i in range(n)]);D=((X[:,None,:]-X[None,:,:])**2).sum(2);g=(D*G).astype(np.int64);v={}
 for S in range(1<<n):
  ix=[i for i in range(n)if S>>i&1];v[S]=exact_soft([[F.from_float(float(D[i,j]))for j in ix]for i in ix],C)
 valid=[(S,v[S]+v[((1<<n)-1)^S])for S in v if k<=S.bit_count()<=n-k]
 for labels in itertools.product(range(3),repeat=n):
  a=sum(1<<i for i,z in enumerate(labels)if z==1);b=sum(1<<i for i,z in enumerate(labels)if z==2)
  vals=[w for S,w in valid if S&a==a and not S&b]
  if not vals:continue
  ids=[[i for i in range(n)if S>>i&1]for S in [a,b]]
  fs=[max(0,np.nextafter(float(v[S]),-np.inf)) for S in [a,b]];lb=padded(g,ids,fs,k);assert F.from_float(lb)<=min(vals),(t,a,b,lb,min(vals));strict+=lb>float(v[a]+v[b])+1e-10;checks+=1
 print(t,checks,flush=True)
json.dump(dict(checks=checks,strict_vs_unpadded=strict,contradictions=0),open('padded_projection_oracle.json','w'))
