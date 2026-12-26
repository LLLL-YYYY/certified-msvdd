"""Cardinality-completion projection certificate for the published constrained
K-MSVDD model. Branch only on selected full-data core assignments; each projected
node charges a feasible dual witness to at least k=ceil(1/C) members per group,
including required outside padding. The same row cost / disjoint capacity
minimum is evaluated over all full-data unassigned points; no original
constraints are removed from the upper witness. Core leaf bounds are valid
for every full completion, not claimed exact unless global interval closes.
"""
import numpy as np,math,time,json,heapq,itertools
from fractions import Fraction as Fr
from guarded import G,down,sumdown
from occupancy_lower import H
from fast_capacity import capacity
from kernel_guarded import KernelGuarded,rbf_grids,assign_minimum

def padded(D,ids,fs,k,cache=None):
 n=len(D);allids=set(i for v in ids for i in v);key=sum(1<<int(i)for i in allids);
 if cache is not None and key in cache:U,P=cache[key]
 else:
  U=np.array([i for i in range(n)if i not in allids],int);P=np.column_stack([np.zeros(len(U),np.int64),np.cumsum(np.sort(D[np.ix_(U,U)],axis=1)[:,:min(k,len(U))],axis=1,dtype=np.int64)])
  if cache is not None:cache[key]=(U,P)
 r=[max(0,k-len(v))for v in ids]
 if sum(r)>len(U):return math.inf
 # Exact two-completion minimisation when the other group is already saturated.
 # Pair i,h must be consistent rather than choosing independent row neighbours.
 if sorted(r)==[0,2]:
  j=r.index(2);ix=ids[j];cross=D[np.ix_(U,ix)].sum(axis=1,dtype=np.int64)
  internal=int(D[np.ix_(ix,ix)].sum(dtype=np.int64))//2
  val=D[np.ix_(U,U)]+cross[:,None]+cross[None,:]
  np.fill_diagonal(val,np.iinfo(np.int64).max)
  pair=int(val.min());lo=Fr(internal+pair,k*k*G)+Fr.from_float(fs[1-j]);return max(0,down(lo))
 base=0;rows=[];den=2*k*k*G
 for ix,f,rr in zip(ids,fs,r):
  if not rr:
   base+=int(Fr.from_float(f)*H);rows.append(np.zeros(len(U),np.int64));continue
  cross=D[np.ix_(U,ix)].sum(axis=1,dtype=np.int64);internal=int(D[np.ix_(ix,ix)].sum(dtype=np.int64));base+=internal*H//den
  z=2*cross+P[:,rr];assert int(z.max(initial=0))*H<2**63
  rows.append(z*H//den)
 # Optional rest is a third category with zero cost: disjoint padding exactly.
 v=base+capacity(rows+[np.zeros(len(U),np.int64)],r+[len(U)-sum(r)])
 return max(0,down(Fr(v,H)))

def best_core(g,I,limit,upper):
 st=time.perf_counter();cnt=itertools.count();cmask=sum(1<<i for i in I);anchor=I[0];Q=[(0.,-1,next(cnt),(1<<anchor,0),cmask^(1<<anchor),False)];closed=math.inf;nodes=0;leaves=0;calls=0;cache={};prefix_cache={};min_leaf=None;min_leaf_value=math.inf
 def bound(masks):
  key=tuple(sorted(masks))
  if key in cache:return cache[key]
  fs=[g.fit(s)for s in masks];ids=[f[4] for f in fs];lo=max(sumdown(f[0]for f in fs),padded(g.Dlo,ids,[f[0] for f in fs],g.kmin,prefix_cache));cache[key]=lo;return lo
 while Q and time.perf_counter()-st<limit:
  lb,nd,_,masks,rem,done=heapq.heappop(Q);nodes+=1
  if lb>=upper-g.eps:closed=min(closed,lb);continue
  if not done:
   lb=max(lb,bound(masks));calls+=1
   if lb>=upper-g.eps:closed=min(closed,lb);continue
   if Q and lb>Q[0][0]+g.eps:heapq.heappush(Q,(lb,nd,next(cnt),masks,rem,True));continue
  if not rem:
   closed=min(closed,lb);leaves+=1
   if lb<min_leaf_value:min_leaf_value=lb;min_leaf=masks
   continue
  # Stop after core coverage; all outside allocations already relaxed jointly.
  i=next(i for i in I if rem>>i&1);nr=rem^(1<<i)
  for j in range(2):
   nm=list(masks);nm[j]|=1<<i;u=tuple(nm);v=max(lb,sumdown(g.fit(s)[0]for s in u))
   if v>=upper-g.eps:closed=min(closed,v)
   else:heapq.heappush(Q,(v,nd-1,next(cnt),u,nr,False))
 lb=min(upper,closed,Q[0][0]if Q else math.inf)
 return dict(nodes=nodes,calls=calls,leaves=leaves,frontier=len(Q),dual=lb,elapsed=time.perf_counter()-st,core=I,minimum_leaf_masks=[str(x)for x in min_leaf] if min_leaf else None,minimum_leaf_value=min_leaf_value if min_leaf else None,status='complete_projection'if not Q else 'timelimit')

def run(q,limit=100):
 X=np.load(q['origin']).T;g=KernelGuarded(X,q['C'],2,q['sigma'],limit=limit);g.warm();n=g.n
 # Cumulative mode: independently replay earlier feasible masks, not a fresh timing claim.
 for f in ['scip_kernel_full_results.jsonl','kernel_adaptive_core_results.jsonl','support_core_long_results.jsonl','cardinal_core_results.jsonl']:
  for r in map(json.loads,open(f)):
   if r.get('dataset')==q['dataset']and 'assignment_masks'in r and r.get('sigma')==q['sigma']:
    g.update([int(v)for v in r['assignment_masks']])
 ub=g.ub;st=time.perf_counter();order=[]
 rank=[list(np.argsort(-g.best[0][j],kind='stable')) for j in range(2)]
 for pos in range(n):
  for j in range(2):
   i=int(rank[j][pos]);
   if g.best[0][j,i]>0 and i not in order:order.append(i)
 D=g.D
 while len(order)<n:
  v=D[:,order].min(axis=1)if order else D.max(axis=1);v[order]=-1;order.append(int(v.argmax()))
 lower=0.;logs=[]
 for m in [16,20,24,28,32,40,48,64,80,n]:
  if m>n:continue
  rem=limit-(time.perf_counter()-st)
  if rem<.1:break
  r=best_core(g,order[:m],min(rem, max(4,limit*.25)),ub);lower=max(lower,r['dual']);r['cumulative_lower']=lower;logs.append(r);print(q['dataset'],m,r['status'],r['dual'],(ub-lower)/ub,r['elapsed'],flush=True)
  if upper_close:=ub-lower<=g.eps:break
 return dict(dataset=q['dataset'],n=n,C=q['C'],p=2,sigma=q['sigma'],minimum_size=g.kmin,origin=q['origin'],primal=ub,dual=lower,gap=(ub-lower)/ub,status='interval_target'if ub-lower<=g.eps else 'interval_open',elapsed=time.perf_counter()-st,logs=logs,assignment_masks=[str(s)for s in g.best[2]],beta_witnesses=g.best_witness,radii=g.best[1].tolist(),upper_exact_numerator=g.upper_exact.numerator,upper_exact_denominator=g.upper_exact.denominator)
if __name__=='__main__':
 import sys
 for q in map(json.loads,open('kernel_pilot.jsonl')):
  if q['dataset']not in ['BCWO','segment']:continue
  r=run(q,limit=float(sys.argv[1])if len(sys.argv)>1 else 100)
  with open('padded_projection_fast_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
