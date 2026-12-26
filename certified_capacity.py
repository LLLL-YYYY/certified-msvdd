"""Exact integer capacity allocation for any small number of group labels.

A floating Hungarian solution is used only to propose a feasible assignment.
The complete directed group-exchange graph uses exact integer arc costs.
A negative directed cycle gives a feasible strictly improving cycle exchange.
Otherwise exact Bellman--Ford potentials certify optimality by the assignment
LP dual equality. No numerical objective or residual is trusted.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

def certified_capacity(costs,sizes,return_certificate=False):
 sizes=list(map(int,sizes));n=sum(sizes);assert all(s>=0 for s in sizes)
 assert len(costs)==len(sizes) and all(len(c)==n for c in costs)
 if not n:return (0,dict(cycles=0,dual=0)) if return_certificate else 0
 ids=[j for j,s in enumerate(sizes)if s];S=[sizes[j]for j in ids];p=len(S)
 c=[[int(x)for x in costs[j]]for j in ids]
 slots=np.repeat(np.arange(p),S);M=np.array(c,dtype=np.float64).T
 rows,cols=linear_sum_assignment(M[:,slots]);lab=np.empty(n,int);lab[rows]=slots[cols]
 def value():return sum(c[int(j)][i]for i,j in enumerate(lab))
 cycles=0
 while True:
  E=[[None]*p for _ in range(p)];W=[[-1]*p for _ in range(p)]
  for i,j in enumerate(lab):
   j=int(j);base=c[j][i]
   for h in range(p):
    d=c[h][i]-base
    if E[j][h] is None or d<E[j][h]:E[j][h]=d;W[j][h]=i
  assert all(x is not None for row in E for x in row)
  d=[0]*p;prev=[-1]*p;last=-1
  for k in range(p):
   last=-1
   for j in range(p):
    for h in range(p):
     if d[h]>d[j]+E[j][h]:d[h]=d[j]+E[j][h];prev[h]=j;last=h
   if last<0:break
  if last<0:
   assert all(d[h]-d[j]<=E[j][h]for j in range(p)for h in range(p))
   dual=sum(min(c[j][i]-d[j]for j in range(p))for i in range(n))+sum(s*x for s,x in zip(S,d))
   v=value();assert dual==v and np.bincount(lab,minlength=p).tolist()==S
   return (v,dict(cycles=cycles,dual=dual,assignment=[ids[int(j)]for j in lab],potentials={ids[j]:d[j]for j in range(p)}))if return_certificate else v
  v=last
  for _ in range(p):v=prev[v];assert v>=0
  start=v;cyc=[]
  while True:
   u=prev[v];assert u>=0;cyc.append((u,v,W[u][v]));v=u
   if v==start:break
   assert len(cyc)<=p
  delta=sum(E[u][v]for u,v,_ in cyc);assert delta<0 and len({i for _,_,i in cyc})==len(cyc)
  old=value()
  for u,v,i in cyc:assert lab[i]==u;lab[i]=v
  assert value()==old+delta;cycles+=1

if __name__=='__main__':
 import itertools,json,random
 rng=random.Random(20261226);cnt=0;repaired=0;large=0
 for p in [2,3,4,5]:
  for n in range(1,8):
   for t in range(8):
    S=[0]*p
    for i in range(n):S[rng.randrange(p)]+=1
    c=[[rng.randrange(-50,101)+(rng.choice([-1,1])*2**55 if t%2==0 else 0)for i in range(n)]for j in range(p)]
    ex=min(sum(c[j][i]for i,j in enumerate(x))for x in itertools.product(range(p),repeat=n)if [x.count(j)for j in range(p)]==S)
    v,info=certified_capacity(c,S,True);assert ex==v;repaired+=info['cycles'];cnt+=1;large+=t%2==0
 # Construct deliberately float-indistinguishable costs needing exact repair.
 for p in range(2,9):
  n=p;c=[[2**60+(0 if j==(i+1)%p else 1)for i in range(n)]for j in range(p)]
  v,info=certified_capacity(c,[1]*p,True);assert v==n*2**60;repaired+=info['cycles'];cnt+=1;large+=1
 out=dict(exact_capacity_checks=cnt,large_integer_checks=large,negative_cycle_repairs=repaired,contradictions=0)
 print(out);json.dump(out,open('certified_capacity_oracle.json','w'),indent=2)
