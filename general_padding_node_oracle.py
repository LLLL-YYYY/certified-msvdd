from general_padded import general_pad
from exact_oracle import exact_soft
from fractions import Fraction as F
from guarded import G
import random,itertools,numpy as np,json
r=random.Random(20261226);checks=0;strict=0
for t in range(8):
 n=8+t%2;p=4;C=F(1,2)if t%4<2 else F(3,5);k=2
 X=np.array([[r.randrange(-4,5)/4 for _ in range(2)]for _ in range(n)])
 D=((X[:,None,:]-X[None,:,:])**2).sum(2);g=(D*G).astype(np.int64);cost={}
 for S in range(1<<n):
  ix=[i for i in range(n)if S>>i&1];cost[S]=exact_soft([[F.from_float(float(D[i,j]))for j in ix]for i in ix],C)
 valid=[]
 for lab in itertools.product(range(p),repeat=n):
  if min(lab.count(j)for j in range(p))<k:continue
  masks=[sum(1<<i for i,z in enumerate(lab)if z==j)for j in range(p)]
  valid.append((masks,sum(cost[s]for s in masks)))
 mm=np.array([v[0]for v in valid],dtype=np.int64);vals=[v[1]for v in valid]
 for q in range(500):
  # Half arbitrary partial assignments, half guaranteed feasible prolongations.
  if q%2:
   full=valid[r.randrange(len(valid))][0];masks=[s&sum(1<<i for i in range(n)if r.randrange(2))for s in full]
  else:
   labels=[r.randrange(p+1)for _ in range(n)];masks=[sum(1<<i for i,v in enumerate(labels)if v==j)for j in range(p)]
  ids=[[i for i in range(n)if s>>i&1]for s in masks]
  feasible=np.flatnonzero(np.all((mm & np.array(masks)[None,:])==np.array(masks)[None,:],axis=1))
  fs=[max(0,np.nextafter(float(cost[s]),-np.inf))for s in masks];lb=general_pad(g,ids,fs,k)
  if not len(feasible):assert np.isinf(lb)
  else:
   opt=min(vals[i]for i in feasible);assert F.from_float(lb)<=opt,(t,masks,lb,opt)
   strict+=lb>float(sum(cost[s]for s in masks))+1e-10
  checks+=1
 print(t,checks,flush=True)
o=dict(checks=checks,strict_vs_unpadded=strict,contradictions=0);print(o);json.dump(o,open('general_padding_node_oracle.json','w'))
