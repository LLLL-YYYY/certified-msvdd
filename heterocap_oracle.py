"""Independent Fraction KKT active-set enumeration for differing point caps.
Exact rational Euclidean and Hilbert-feature metrics; all assignments and
conditional profile bounds independently checked."""
import itertools,random,json,math
from fractions import Fraction as F
import numpy as np
from exact_oracle import lin
from heterocap_cert import Hetero,profile_bound
from guarded import G

def exact_soft(D,Cs):
 n=len(D)
 if n<2:return F(0)
 m=min(F(1),sum(Cs));
 def val(a):return sum(a[i]*a[j]*D[i][j]for i in range(n)for j in range(i))/m
 if m==sum(Cs):return val(Cs)
 for lab in itertools.product(range(3),repeat=n):
  fixed=[i for i,t in enumerate(lab)if t==2];free=[i for i,t in enumerate(lab)if t==1];r=m-sum(Cs[i]for i in fixed)
  if r<0 or r>sum(Cs[i]for i in free):continue
  a=[Cs[i]if i in fixed else F(0)for i in range(n)]
  if free:
   A=[[D[i][j]for j in free]+[-F(1)]for i in free]+[[F(1)]*len(free)+[F(0)]];rhs=[-sum(a[j]*D[i][j]for j in fixed)for i in free]+[r];v=lin(A,rhs)
   if v is None or any(x<0 or x>Cs[i]for i,x in zip(free,v[:-1])):continue
   for i,x in zip(free,v[:-1]):a[i]=x
   lam=v[-1]
  elif r!=0:continue
  g=[sum(D[i][j]*a[j]for j in range(n))for i in range(n)]
  if not free:lam=max((g[i]for i,t in enumerate(lab)if t==0),default=min(g[i]for i in fixed))
  if any(g[i]>lam for i,t in enumerate(lab)if t==0)or any(g[i]<lam for i in fixed):continue
  return val(a)
 raise RuntimeError('no exact active set')

if __name__=='__main__':
 rng=random.Random(20261231);cases=[];count=0;part=0;sub=0
 for t in range(20):
  n=5+t%2;d=2+t%2;C=[F(1,10),F(3,10),F(7,10)][t%3];q=[rng.randrange(1,10)for i in range(n)];Cs=[n*C*F(i,sum(q))for i in q];x=[[F(rng.randrange(-4,5),4)for _ in range(d)]for i in range(n)];
  # Nonlinear rational Hilbert feature map in half the cases.
  feat=[v+[v[0]*v[1]] if t%2 else v for v in x];D=[[sum((a-b)**2for a,b in zip(u,v))for v in feat]for u in feat];g=np.array([[int(v*G)for v in row]for row in D],np.int64);k=Hetero(np.array(x,float),float(C),q=q,limit=3,grids=(g,g),D=np.array(D,float));cache={}
  for S in range(1<<n):
   ix=[i for i in range(n)if S>>i&1];cache[S]=exact_soft([[D[i][j]for j in ix]for i in ix],[Cs[i]for i in ix]);f=k.fit(S);assert F.from_float(f[0])<=cache[S];sub+=1
  allS=(1<<n)-1;vals={S:cache[S]+cache[allS^S]for S in range(1<<n)};true=min(vals.values());part+=len(vals);r=k.run();assert F.from_float(r['dual'])<=true<=F(r['upper_exact_numerator'],r['upper_exact_denominator']),(t,true,r)
  for label in itertools.product(range(3),repeat=n):
   a=sum(1<<i for i,j in enumerate(label)if j==1);b=sum(1<<i for i,j in enumerate(label)if j==2);ids=[k.fit(s)[4]for s in [a,b]];ws=[k.fit(s)[5]for s in [a,b]];U=np.array([i for i,j in enumerate(label)if j==0],int)
   for size in range(max(1,int(a.bit_count())),min(n-1,n-b.bit_count())+1):
    feasible=[v for S,v in vals.items()if S.bit_count()==size and (S&a)==a and (S&b)==0]
    if not feasible:continue
    lb=profile_bound(g,k.cap,ids,ws,U,(size,n-size));assert F.from_float(lb)<=min(feasible),(t,a,b,size,lb,min(feasible));count+=1
  cases.append(dict(t=t,model='nonlinear_rational_Hilbert'if t%2 else 'Euclidean',exact=str(true),lb=r['dual'],ub=r['primal'],status=r['status']))
 print('PASS',len(cases),'subsets',sub,'partitions',part,'conditional',count);open('heterocap_oracle.json','w').write(json.dumps(dict(cases=cases,subsets=sub,partitions=part,conditional=count,contradictions=0),indent=2))
