from kernel_general_profile import KernelGeneralProfile
from exact_oracle import exact_soft
from fractions import Fraction as F
from guarded import G
import random,itertools,numpy as np,json
r=random.Random(20261226);total=0;out=[]
for k in range(8):
 n=8+k%2;p=4;C=F(1,2)if k%4<2 else F(3,5);X=np.array([[r.randrange(-4,5)/4 for _ in range(2)]for i in range(n)]);D=((X[:,None,:]-X[None,:,:])**2).sum(2);g=(D*G).astype(np.int64);cost={}
 for S in range(1<<n):
  ix=[i for i in range(n)if S>>i&1];cost[S]=exact_soft([[F.from_float(float(D[i,j]))for j in ix]for i in ix],C)
 best=None;cnt=0;mi=(C.denominator+C.numerator-1)//C.numerator
 for lab in itertools.product(range(p),repeat=n):
  sizes=[lab.count(j)for j in range(p)]
  if min(sizes)<mi:continue
  masks=[sum(1<<i for i,z in enumerate(lab)if z==j)for j in range(p)]
  val=sum(cost[s]for s in masks);best=val if best is None else min(best,val);cnt+=1
 solver=KernelGeneralProfile(X,float(C),p,1.,grids=(g,g),limit=10,fast=True);solver.D=D
 rr=solver.run();assert F.from_float(rr['dual'])<=best<=F(rr['upper_exact_numerator'],rr['upper_exact_denominator']),(k,best,rr)
 sizes=[int(s).bit_count()for s in rr['assignment_masks']];assert min(sizes)>=mi
 total+=cnt;out.append(dict(k=k,n=n,p=p,C=str(C),assignments=cnt,exact=str(best),lower=rr['dual'],upper=rr['primal'],status=rr['status']));print(k,cnt,rr['status'],flush=True)
json.dump(dict(cases=out,assignments=total,contradictions=0),open('kernel_general_oracle.json','w'),indent=2)
