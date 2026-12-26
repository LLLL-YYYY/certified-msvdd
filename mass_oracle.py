import random,itertools,math,json
from fractions import Fraction as Fr
import numpy as np
from exact_oracle import exact_soft
from conditional_mass import conditional_mass
from kernel_guarded import KernelGuarded
from guarded import G
rng=random.Random(20261228);checks=0;wins=0;cases=[]
from kernel_occupancy import conditional
for t in range(12):
 n=6;C=Fr('0.5')if t%2 else Fr('0.4');kmin=math.ceil(1/C);x=np.array([[rng.randrange(-4,5)/4 for _ in range(2)]for _ in range(n)]);D=(((x[:,None,:]-x[None,:,:])**2).sum(axis=2)*G).astype(np.int64);oracle={}
 for S in range(1<<n):
  ix=[i for i in range(n)if S>>i&1];oracle[S]=exact_soft([[Fr(int(D[i,j]),G)for j in ix]for i in ix],C)
 vals={S:oracle[S]+oracle[((1<<n)-1)^S]for S in range(1<<n)if S.bit_count()>=kmin and n-S.bit_count()>=kmin};k=KernelGuarded(x,float(C),2,1.,limit=1,grids=(D,D));k.D=D/G
 for lab in itertools.product(range(3),repeat=n):
  a=sum(1<<i for i,v in enumerate(lab)if v==1);b=sum(1<<i for i,v in enumerate(lab)if v==2);fs=[v for S,v in vals.items()if(S&a)==a and(S&b)==0]
  if not fs:continue
  w=[]
  for s in [a,b]:
   f=k.fit(s);w.append(k.quant(f[5]))
  lb=conditional_mass(D,[a,b],n,kmin,float(C),w);assert Fr.from_float(lb)<=min(fs),(t,a,b,lb,min(fs));checks+=1;wins+=lb>conditional(D,[a,b],n,kmin)+1e-12
 cases.append(dict(case=t,exact=str(min(vals.values()))))
print('PASS',checks,'strict vs conditional',wins);open('mass_oracle.json','w').write(json.dumps(dict(checks=checks,strict=wins,violations=0,cases=cases),indent=2))
