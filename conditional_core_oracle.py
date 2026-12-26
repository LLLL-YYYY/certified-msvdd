import json,random,itertools
from fractions import Fraction as Fr
import numpy as np
from exact_oracle import exact_soft
from conditional_core_table import CoreTable
from guarded import G,sumdown,down
rng=random.Random(1337);checks=0;cases=[];pchecks=0
for z in range(12):
 n=6;C=Fr([1,3,5][z%3],10);X=np.array([[rng.randrange(-4,5)/4 for _ in range(2)]for i in range(n)]);D=((X[:,None,:]-X[None,:,:])**2).sum(axis=2);grid=(D*G).astype(np.int64);cc={}
 for S in range(1<<n):
  ix=[i for i in range(n)if S>>i&1];cc[S]=exact_soft([[Fr.from_float(float(D[i,j]))for j in ix]for i in ix],C)
 fullmask=(1<<n)-1;v={S:cc[S]+cc[fullmask^S]for S in range(1<<n)};core=CoreTable(X,grid,grid,list(range(n)),float(C),1.);a=CoreTable(X,grid,grid,[0,2,4],float(C*2),1.);b=CoreTable(X,grid,grid,[1,3,5],float(C*2),1.)
 for lab in itertools.product(range(3),repeat=n):
  m0=sum(1<<i for i,c in enumerate(lab)if c==1);m1=sum(1<<i for i,c in enumerate(lab)if c==2);true=min(v[S]for S in v if S&m0==m0 and not S&m1);lo=core.lower((m0,m1));assert Fr.from_float(lo)<=true;checks+=1;pack=max(0,down(Fr.from_float(sumdown([a.lower((m0,m1)),b.lower((m0,m1))]))/2));assert Fr.from_float(pack)<=true;pchecks+=1
 cases.append(dict(case=z,exact=str(min(v.values())),root=core.root,packed=(a.root+b.root)/2))
print('PASS',checks,pchecks);open('conditional_core_oracle.json','w').write(json.dumps(dict(conditional=checks,packed=pchecks,contradictions=0,cases=cases),indent=2))
