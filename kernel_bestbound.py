"""Best-bound conditional occupancy with deferred expansion, and incumbent-guided
point ordering (ordering only, never feasibility pruning)."""
import numpy as np,time,math,itertools,heapq,json
from kernel_occupancy import KernelOccupancy,conditional
from occupancy_lower import root_lower
from guarded import sumdown
from kernel_guarded import scores
class KB(KernelOccupancy):
 def child(self,masks,remaining,lb):
  f,b,_=self.state(masks);lb=max(lb,b);inds=np.array([i for i in range(self.n)if remaining>>i&1],int);sel=[i for v in f for i in v[4]];ex=[]
  for j,x in enumerate(f):
   rest=sumdown(t[0]for k,t in enumerate(f)if k!=j);ex.append(np.nextafter(rest+self.extension(x,inds),-np.inf))
  if len(masks)<2:ex.append(np.full(len(inds),b))
  mins=np.min(ex,axis=0);lower=max(lb,float(mins.max()))
  # prefer high discriminatory cost between children, then high min; if empty group,
  # maximize farthest anchor distance (branch labels equivalent otherwise).
  if len(masks)==1:v=int(self.D[np.ix_(inds,sel)].min(axis=1).argmax())
  else:
   ds=np.abs(ex[0]-ex[1]);v=int(np.argmax(ds+.25*(mins-b)))
  i=int(inds[v]);rem=remaining^(1<<i);out=[]
  for j in range(len(masks)+(len(masks)<2)):
   nm=list(masks)
   if j==len(nm):nm.append(1<<i);b0=b
   else:nm[j]|=1<<i;b0=sumdown([t[0]for k,t in enumerate(f)if k!=j]+[self.fit(nm[j])[0]])
   if sum(max(0,self.kmin-s.bit_count())for s in nm)+(2-len(nm))*self.kmin>rem.bit_count():continue
   out.append((max(lower,b0),tuple(nm),rem))
  return lower,out
 def run(self):
  assert self.p==2 and self.kmin>0
  st=time.perf_counter();self.deadline=st+self.limit;self.warm();root,wi=root_lower(self.Dlo,self.C,2,self.kmin,False);i=int(self.D.max(axis=1).argmax());c=itertools.count();heap=[(root,-1,next(c),(1<<i,),((1<<self.n)-1)^(1<<i),False)];closed=math.inf;occ=0;requeued=0
  while heap and time.perf_counter()<self.deadline:
   lb,negdepth,_,masks,rem,done=heapq.heappop(heap);self.nodes+=1
   if lb>=self.ub-self.eps:closed=min(closed,lb);continue
   if not rem:self.update(masks);closed=min(closed,lb);continue
   dep=-negdepth
   if not done and (self.n<=80 or dep<=18 or rem.bit_count()<=16):
    lb=max(lb,conditional(self.Dlo,masks,self.n,self.kmin));occ+=1
    if lb>=self.ub-self.eps:closed=min(closed,lb);continue
    if heap and lb>heap[0][0]+self.eps:
     heapq.heappush(heap,(lb,negdepth,next(c),masks,rem,True));requeued+=1;continue
   lower,ch=self.child(masks,rem,lb)
   if lower>=self.ub-self.eps:closed=min(closed,lower);continue
   for b,nm,rr in ch:
    if b>=self.ub-self.eps:closed=min(closed,b)
    else:heapq.heappush(heap,(b,negdepth-1,next(c),nm,rr,False))
  L=min(self.ub,closed,heap[0][0]if heap else math.inf);return dict(mode='rbf_deferred_occupancy',status='interval_complete'if not heap else 'timelimit',elapsed=time.perf_counter()-st,nodes=self.nodes,frontier=len(heap),occupancy_calls=occ,requeued=requeued,root_lower=root,root_witness=wi,primal=self.ub,dual=L,gap=(self.ub-L)/max(1e-12,self.ub),centers=self.best[0].tolist(),radii=self.best[1].tolist(),minimum_size=self.kmin,beta_witnesses=self.best_witness,assignment_masks=[str(x)for x in self.best[2]],sigma=self.sigma,upper_exact_numerator=self.upper_exact.numerator,upper_exact_denominator=self.upper_exact.denominator)
if __name__=='__main__':
 from pathlib import Path
 from sklearn.metrics import roc_auc_score
 for line in open('kernel_pilot.jsonl'):
  q=json.loads(line);f=Path(q['origin']);X=np.load(f).T;t=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1
  st=time.perf_counter();r=KB(X,q['C'],q['p'],q['sigma'],limit=8).run();r.update(dataset=q['dataset'],n=len(X),p=q['p'],C=q['C'],origin=str(f),total_elapsed=time.perf_counter()-st,auc=float(roc_auc_score(y,scores(X,T,r))));print(r['dataset'],r['status'],r['gap'],r['auc'],r['total_elapsed'],flush=True)
  with open('kernel_bestbound_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
