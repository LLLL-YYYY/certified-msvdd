"""Exact three-group integer capacity assignment via ordered exchange.
Sort by c1-c2. An optimal assignment exists with every group-1 point before every
 group-2 point among non-group-3 points. Optimize the separator using prefix and
 suffix heaps. This is independently checked by exhaustive partitions.
"""
import heapq,itertools,math,json,time
import numpy as np
from fractions import Fraction as Fr
from occupancy_lower import cost_table,profile_lower,profiles,H,binary
from guarded import down,G

def smallest_prefix(cost,k):
 n=len(cost);out=[None]*(n+1);q=[];s=0
 if k==0:return [0]*(n+1)
 for i,d in enumerate(cost):
  a=int(d);heapq.heappush(q,-a);s+=a
  if len(q)>k:s+=heapq.heappop(q)
  if len(q)==k:out[i+1]=s
 return out

def ternary(a,b,c,na,nb):
 n=len(a);assert 0<=na<=n and 0<=nb<=n-na
 if na==0:return binary(b,c,nb)
 if nb==0:return binary(a,c,na)
 if na+nb==n:return binary(a,b,na)
 order=np.argsort(a-b,kind='stable');xx=(a-c)[order];yy=(b-c)[order]
 left=smallest_prefix(xx,na);right=smallest_prefix(yy[::-1],nb);v=min(left[t]+right[n-t]for t in range(na,n-nb+1));return int(c.sum())+v

def capacity(costs,sizes):
 p=len(sizes)
 if p==1:return int(costs[0].sum())
 if p==2:return binary(costs[0],costs[1],sizes[0])
 if p==3:return ternary(*costs,sizes[0],sizes[1])
 raise ValueError('p>3')

def root(D,C,p=3,kmin=1,atmost=True):
 A=cost_table(D,C);v=None;arg=None;prev=None;cnt=0;better=0;st=time.perf_counter()
 for sizes in profiles(len(D),p,kmin,atmost):
  cc=[A[:,s]for s in sizes];w=capacity(cc,sizes);old=profile_lower(A,sizes);assert w>=old
  better+=w>old;cnt+=1;prev=old if prev is None else min(prev,old)
  if v is None or w<v:v=w;arg=sizes
 return dict(lower=max(0,down(Fr(v,H))),old=max(0,down(Fr(prev,H))),arg=arg,count=cnt,strict=better,elapsed=time.perf_counter()-st)
if __name__=='__main__':
 rng=np.random.default_rng(42);cnt=0
 for n in [4,5,6,7,8]:
  for z in range(20):
   a,b,c=rng.integers(-50,100,size=(3,n));na=z%(n+1);nb=(z//3)%(n-na+1);ex=min(sum(int([a,b,c][g][i])for i,g in enumerate(lab))for lab in itertools.product(range(3),repeat=n)if lab.count(0)==na and lab.count(1)==nb);assert ternary(a,b,c,na,nb)==ex;cnt+=1
 print('PASS exact ternary',cnt,flush=True)
 from pathlib import Path
 from guarded import Guarded
 for r in map(json.loads,open('core_results.jsonl')):
  if r['p']!=3:continue
  X=np.load(r['origin']).T;g=Guarded(X,r['C'],3,limit=1);q=root(g.Dlo,r['C'],3,1,True);q.update(dataset=r['dataset'],n=len(X),p=3,C=r['C'],primal=r['primal'],core_lower=r['dual'],origin=r['origin']);print(q,flush=True)
  with open('ternary_root_results.jsonl','a')as o:o.write(json.dumps(q)+'\n')
