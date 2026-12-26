"""Conditional row lower bound with exact group capacities, p=2 kernel model.
Preserve all fixed members and forbid members already allocated to the other group.
Best-first maintains exact terminal/frontier lower bound under a time limit.
"""
import numpy as np,time,math,heapq,itertools,json
from fractions import Fraction as Fr
from guarded import G,down,sumdown
from occupancy_lower import H,binary,root_lower
from kernel_guarded import KernelGuarded,scores

def conditional(Dlo,masks,n,kmin):
 I=[np.array([i for i in range(n)if s>>i&1],int)for s in masks];I+=( [np.array([],int)] if len(I)==1 else [] );a,b=map(len,I);U=np.setdiff1d(np.arange(n),np.r_[I[0],I[1]],assume_unique=True);r=len(U)
 if max(a,kmin)+max(b,kmin)>n:return float('inf')
 S=np.sort(Dlo[:,U],axis=1);P=np.column_stack([np.zeros(n,dtype=np.int64),np.cumsum(S,axis=1,dtype=np.int64)]);M=[Dlo[:,v].sum(axis=1,dtype=np.int64) for v in I];ans=None
 # For assigned point, mandatory sum covers all fixed members (self diagonal 0).
 # For unassigned point, prefix of length s-len(I) includes self=0, leaving one fewer other member.
 for s1 in range(max(a,kmin),n-max(b,kmin)+1):
  s2=n-s1;t=s1-a;v=s2-b
  if not (0<=t<=r and 0<=v<=r):continue
  q1=M[0]+P[:,t];q2=M[1]+P[:,v];assert max(int(q1.max()),int(q2.max()))*H<2**63
  c1=q1*H//(2*s1*s1*G);c2=q2*H//(2*s2*s2*G)
  val=int(c1[I[0]].sum()+c2[I[1]].sum())+binary(c1[U],c2[U],t);ans=val if ans is None else min(ans,val)
 return float('inf')if ans is None else max(0,down(Fr(ans,H)))

class KernelOccupancy(KernelGuarded):
 def child(self,masks,remaining,lb):
  f,b,_=self.state(masks);lb=max(lb,b);inds=np.array([i for i in range(self.n)if remaining>>i&1],int);sel=[i for v in f for i in v[4]]
  ex=[]
  for j,x in enumerate(f):
   rest=sumdown(t[0]for k,t in enumerate(f)if k!=j);ex.append(np.nextafter(rest+self.extension(x,inds),-np.inf))
  if len(masks)<2:ex.append(np.full(len(inds),b))
  mins=np.min(ex,axis=0);v=int(mins.argmax());lb=max(lb,float(mins[v]));
  if mins[v]-b<self.eps:v=int(self.D[np.ix_(inds,sel)].min(axis=1).argmax())
  i=int(inds[v]);rem=remaining^(1<<i);out=[]
  for j in range(len(masks)+(len(masks)<2)):
   nm=list(masks)
   if j==len(nm):nm.append(1<<i);b0=b
   else:nm[j]|=1<<i;b0=sumdown([t[0]for k,t in enumerate(f)if k!=j]+[self.fit(nm[j])[0]])
   if sum(max(0,self.kmin-s.bit_count())for s in nm)+(2-len(nm))*self.kmin>rem.bit_count():continue
   out.append((max(lb,b0),tuple(nm),rem))
  return lb,out
 def run(self):
  assert self.p==2 and self.kmin>0
  st=time.perf_counter();self.deadline=st+self.limit;self.warm();root,wi=root_lower(self.Dlo,self.C,2,self.kmin,False);i=int(self.D.max(axis=1).argmax());c=itertools.count();heap=[(root,next(c),(1<<i,),((1<<self.n)-1)^(1<<i))];closed=math.inf;occ=0
  while heap and time.perf_counter()<self.deadline:
   lb,_,masks,rem=heapq.heappop(heap);self.nodes+=1
   if lb>=self.ub-self.eps:closed=min(closed,lb);continue
   if not rem:self.update(masks);closed=min(closed,lb);continue
   depth=self.n-rem.bit_count()
   if depth<=min(18,self.n//2) or rem.bit_count()<=14:
    lb=max(lb,conditional(self.Dlo,masks,self.n,self.kmin));occ+=1
    if lb>=self.ub-self.eps:closed=min(closed,lb);continue
    # Reinsert with improved priority if some other node is better; immediately expand
    # avoids bookkeeping flags and still preserves truthful frontier bound.
   lower,ch=self.child(masks,rem,lb)
   if lower>=self.ub-self.eps:closed=min(closed,lower);continue
   for b,nm,rr in ch:
    if b>=self.ub-self.eps:closed=min(closed,b)
    else:heapq.heappush(heap,(b,next(c),nm,rr))
  L=min(self.ub,closed,heap[0][0]if heap else math.inf);return dict(mode='rbf_occupancy',status='interval_complete' if not heap else 'timelimit',elapsed=time.perf_counter()-st,nodes=self.nodes,frontier=len(heap),occupancy_calls=occ,root_lower=root,root_witness=wi,primal=self.ub,dual=L,gap=(self.ub-L)/max(1e-12,self.ub),centers=self.best[0].tolist(),radii=self.best[1].tolist(),minimum_size=self.kmin,beta_witnesses=self.best_witness,assignment_masks=[str(x)for x in self.best[2]],sigma=self.sigma,upper_exact_numerator=self.upper_exact.numerator,upper_exact_denominator=self.upper_exact.denominator)
if __name__=='__main__':
 from pathlib import Path
 from sklearn.metrics import roc_auc_score
 for line in open('kernel_pilot.jsonl'):
  q=json.loads(line);f=Path(q['origin']);X=np.load(f).T;t=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1
  st=time.perf_counter();r=KernelOccupancy(X,q['C'],q['p'],q['sigma'],limit=8).run();r.update(dataset=q['dataset'],n=len(X),p=q['p'],C=q['C'],origin=str(f),total_elapsed=time.perf_counter()-st,old_dual=q['dual'],old_primal=q['primal'],auc=float(roc_auc_score(y,scores(X,T,r))));print(r['dataset'],r['status'],r['gap'],r['root_lower'],r['auc'],r['total_elapsed'],flush=True)
  with open('kernel_occupancy_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
