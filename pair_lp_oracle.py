"""Exact combinatorial enumeration independently audits sparse LP certificates,
constraint feasibility and objective underestimation for every integral partition."""
import itertools,json,random,math
from fractions import Fraction as Fr
import numpy as np
from guarded import G
from occupancy_lower import H,profiles
from sparse_pair_lp import PairModel
from exact_oracle import exact_soft

def check():
 rng=random.Random(20261227);cnt=0;pts=0;strict=0;details=[]
 for trial in range(18):
  n=6+trial%2;p=2+trial%2;C=Fr(1,2)if trial%3 else Fr(1,3);X=np.array([[rng.randrange(-4,5)for _ in range(2)]for i in range(n)],int);D=((X[:,None,:]-X[None,:,:])**2).sum(axis=2)*G//16
  M=PairModel(D,C,k=1+trial%3,triangle_limit=500);full=PairModel(D,C,k=n);cache={0:Fr(0)}
  for mask in range(1,1<<n):
   inds=[i for i in range(n)if mask>>i&1];cache[mask]=exact_soft([[Fr(int(D[i,j]),G)for j in inds]for i in inds],C)
  for sizes in profiles(n,p,1,False):
   assigned=[[],*[[]for _ in range(p-1)]]
   if trial%2==0:assigned[0]=[0]
   sols=[]
   for lab in itertools.product(range(p),repeat=n):
    if tuple(lab.count(j)for j in range(p))!=sizes or any(lab[i]!=j for j,ix in enumerate(assigned)for i in ix):continue
    mask=[sum(1<<i for i,l in enumerate(lab)if l==j)for j in range(p)];v=sum(cache[s]for s in mask);pair=Fr(0)
    for j,s in enumerate(sizes):pair+=min(Fr(1),s*C)*sum(Fr(int(D[i,h]),G)for i in range(n)for h in range(i+1,n)if lab[i]==lab[h]==j)/(s*s)
    sols.append((lab,v,pair));pts+=1
   if not sols:continue
   true=min(x[1]for x in sols);qmin=min(x[2]for x in sols)
   for model in [M,full]:
    c,con=model.build(sizes,assigned,steps=5);N=len(c);m=model.m;T=model.T
    for lab,_,pair in sols:
     # Scale all integral x/y and normalized t by T: exact integer replay.
     w=np.zeros(N,np.int64)
     for j in range(p):
      off=j*(2*n+m)
      for i in range(n):
       if lab[i]==j:
        w[off+i]=T;omitted=sum(int(D[i,h])for h in range(n)if h!=i and lab[h]==j and tuple(sorted((i,h)))not in model.lookup);w[off+n+m+i]=omitted
      for eid,(i,h)in enumerate(model.edges):
       if lab[i]==lab[h]==j:w[off+n+eid]=T
     assert np.all(w>=0)and np.all(w<=T)
     for idx,(A,b,sc)in enumerate(con):
      vals=A@w;rhs=b*T;assert np.all(vals==rhs)if idx==0 else np.all(vals<=rhs)
     assert Fr(sum(int(a)*int(b)for a,b in zip(c,w)),T*H)<=pair
    lb,res=model.solve(sizes,assigned,limit=4,steps=5);assert res['status']==0, res;assert Fr.from_float(lb)<=qmin<=true,(trial,sizes,lb,qmin,true);cnt+=1;details.append(dict(trial=trial,sizes=sizes,kind='full'if model is full else 'sparse',lb=lb,exact_pair=str(qmin),true_soft=str(true)))
 print('PASS',cnt,pts,'profile/graph exact LP bounds and integral partition checks',flush=True);open('pair_lp_oracle.json','w').write(json.dumps(dict(bound_checks=cnt,partition_cases=pts,contradictions=0,details=details),indent=2))
if __name__=='__main__':check()
