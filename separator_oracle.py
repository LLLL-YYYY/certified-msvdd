from separator_core import Separator
from exact_oracle import exact_soft
from guarded import G
import numpy as np,json,itertools,random
from fractions import Fraction as Fr
rng=random.Random(20261226);checks=0;strict=0;improv=0
for t in range(12):
 n=6;X=np.array([[rng.randrange(-4,5)/4 for _ in range(2)] for i in range(n)])
 D=((X[:,None,:]-X[None,:,:])**2).sum(2);g=(D*G).astype(np.int64);C=Fr(1+t%4,10);A=[0,1,2,3];B=[2,3,4,5];sp=Separator(X,g,g,A,B,float(C),None)
 v={}
 for s in range(1<<n):
  ix=[i for i in range(n)if s>>i&1];v[s]=exact_soft([[Fr.from_float(float(D[i,j]))for j in ix]for i in ix],C)
 full=(1<<n)-1
 for ll in itertools.product(range(3),repeat=n):
  a=sum(1<<i for i,z in enumerate(ll)if z==1);b=sum(1<<i for i,z in enumerate(ll)if z==2)
  for s in range(a.bit_count(),n-b.bit_count()+1):
   val=min(v[S]+v[full^S]for S in v if S.bit_count()==s and S&a==a and not S&b)
   x=sp.lower((a,b),s,n);assert Fr.from_float(x)<=val,(t,a,b,s,x,val)
   y=sp.independent((a,b));strict+=x>y+1e-12;assert x+1e-12>=y;checks+=1
 print('case',t,'checks',checks,flush=True)
o=dict(checks=checks,strict_vs_independent=int(strict),contradictions=0);print(o);json.dump(o,open('separator_oracle.json','w'))
