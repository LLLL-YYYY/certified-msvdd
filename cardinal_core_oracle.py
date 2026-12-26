import json,itertools,random
from fractions import Fraction as Fr
import numpy as np
from exact_oracle import exact_soft
from cardinal_core_table import CountTable,packed_count
from guarded import G
rng=random.Random(2027);cnt=0;strict=0;cases=[]
for t in range(10):
 n=6;C=Fr(1+(t%4),10);X=np.array([[rng.randrange(-4,5)/4 for _ in range(2)]for i in range(n)]);D=((X[:,None,:]-X[None,:,:])**2).sum(axis=2);g=(D*G).astype(np.int64);cost={}
 for S in range(1<<n):
  ix=[i for i in range(n)if S>>i&1];cost[S]=exact_soft([[Fr.from_float(float(D[i,j]))for j in ix]for i in ix],C)
 allS=(1<<n)-1;vals={S:cost[S]+cost[allS^S]for S in range(1<<n)};a=CountTable(X,g,g,[0,1,2,3],float(C),1.);b=CountTable(X,g,g,[0,2,4],float(C*2),1.);c=CountTable(X,g,g,[1,3,5],float(C*2),1.)
 for lab in itertools.product(range(3),repeat=n):
  first=sum(1<<i for i,j in enumerate(lab)if j==1);second=sum(1<<i for i,j in enumerate(lab)if j==2);mask=first,second
  for s in range(max(1,first.bit_count()),min(n-1,n-second.bit_count())+1):
   v=[z for S,z in vals.items()if S.bit_count()==s and (S&first)==first and not S&second]
   if not v:continue
   true=min(v);lo=a.lower(mask,s,n);pc=packed_count([b,c],mask,s,n,2);assert Fr.from_float(lo)<=true and Fr.from_float(pc)<=true,(t,mask,s,lo,pc,true);cnt+=1;un=(b.vector(mask).min()+c.vector(mask).min())/2;strict+=pc>un+1e-12
 cases.append(dict(case=t,true=str(min(vals.values()))))
print('PASS',cnt,strict);open('cardinal_core_oracle.json','w').write(json.dumps(dict(checks=cnt,strict_vs_independent_min=int(strict),contradictions=0,cases=cases),indent=2))
