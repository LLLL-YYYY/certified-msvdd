"""Independent rational and high-precision checks of new bounds, feasible assignments,
and exact packing. Numeric RBF exp is checked with mpmath 90-digit arithmetic.
"""
from fractions import Fraction as F
from itertools import product
import random,json,math
import numpy as np
import mpmath as mp
from exact_oracle import exact_soft
from kernel_guarded import KernelGuarded,rbf_grids
from kernel_occupancy import conditional,KernelOccupancy
from occupancy_lower import root_lower
from packed_overlap import pack
from guarded import G

def run():
 rng=random.Random(20261226);cnt=0;part=0;packcnt=0;rbcnt=0;kcount=0;cases=[]
 for t in range(16):
  n=6;d=2;C=F(1,2) if t%2 else F(2,5);minimum=math.ceil(1/C);p=2
  x=[[F(rng.randrange(-4,5),4)for _ in range(d)]for _ in range(n)];X=np.array(x,dtype=float);D=[[sum((a-b)**2for a,b in zip(i,j))for j in x]for i in x];Dlo=np.array([[int(v*G)for v in row]for row in D],dtype=np.int64);cache={}
  for C2 in [C,2*C]:
   for mask in range(1<<n):
    ix=[i for i in range(n)if mask>>i&1];cache[C2,mask]=exact_soft([[D[i][j]for j in ix]for i in ix],C2)
  vals={}
  for S in range(1<<n):
   if S.bit_count()>=minimum and n-S.bit_count()>=minimum:vals[S]=cache[C,S]+cache[C,((1<<n)-1)^S];part+=1
  optimum=min(vals.values());lb,wi=root_lower(Dlo,float(C),p,minimum,False);assert F.from_float(lb)<=optimum;cnt+=1
  for lab in product(range(3),repeat=n):
   a=sum(1<<i for i,c in enumerate(lab)if c==1);b=sum(1<<i for i,c in enumerate(lab)if c==2); feasible=[v for s,v in vals.items()if (s&a)==a and (s&b)==0];
   if not feasible:continue
   bnd=conditional(Dlo,[a,b],n,minimum);assert F.from_float(bnd)<=min(feasible),(t,a,b,bnd,min(feasible));cnt+=1
  # Inject exact rational feature distances into Hilbert-space solver, independent of candidate float geometry.
  ks=KernelOccupancy(X,float(C),2,1.,limit=3,grids=(Dlo,Dlo));ks.D=np.array(D,dtype=float);rr=ks.run();assert F.from_float(rr['dual'])<=optimum<=F(rr['upper_exact_numerator'],rr['upper_exact_denominator']),(t,rr,optimum);kcount+=1
  # Overlap packing audit using independently exact subset objectives, and replay exact output.
  rec=[]
  for _ in range(10):
   S=sum(1<<i for i in rng.sample(range(n),rng.randrange(3,6)));ix=[i for i in range(n)if S>>i&1];v=min(cache[2*C,j]+cache[2*C,S^j]for j in range(1<<n)if j&S==j);rec.append(dict(ids=ix,C=float(2*C),dual=max(0,math.nextafter(float(v),-math.inf))))
  l,w,ex=pack(n,float(C),rec);assert ex<=optimum;packcnt+=1
  # independent high precision check exp enclosure for arbitrary decimal sigma.
  sigma=[.125,.7,2.0,5.125][t%4];a,b=rbf_grids(X,sigma);mp.mp.dps=90
  for i in range(n):
   for j in range(i):
    v=2*(1-mp.exp(-mp.mpf(D[i][j].numerator)/D[i][j].denominator/mp.mpf(str(sigma))));assert mp.mpf(int(a[i,j]))/G<=v<=mp.mpf(int(b[i,j]))/G;(rbcnt:=rbcnt+1)
  cases.append(dict(case=t,optimum=str(optimum),lower=rr['dual'],upper=rr['primal'],root=lb))
 print('PASS conditional/root',cnt,'partitions',part,'kernel rational intervals',kcount,'packing',packcnt,'RBF pairs',rbcnt,flush=True)
 open('phase2_oracle.json','w').write(json.dumps(dict(cases=cases,conditional_root_bounds=cnt,feasible_partitions=part,kernel_rational_intervals=kcount,packing=packcnt,rbf_pairs=rbcnt,contradictions=0),indent=2))
if __name__=='__main__':run()
