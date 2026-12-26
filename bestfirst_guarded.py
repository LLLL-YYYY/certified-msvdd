"""Best-lower-first branching with exact outward witness bounds. The minimum over
all live frontier nodes and all closed feasible subtrees is an honest global lower bound.
"""
import heapq,itertools,time,math,json
import numpy as np
from guarded import Guarded,sumdown

class BestFirst(Guarded):
 def __init__(self,*args,global_lower=0.,**kw):super().__init__(*args,**kw);self.global_lower=float(global_lower)
 def children(self,masks,remaining,lb):
  fits,start,_=self.state(masks);lb=max(start,lb,self.global_lower);inds=np.array([i for i in range(self.n)if remaining>>i&1],int)
  if len(inds)==0:return lb,[]
  sel=[i for f in fits for i in f[4]]
  ex=[]
  for j,f in enumerate(fits):
   rest=sumdown(f2[0]for k,f2 in enumerate(fits)if k!=j);ex.append(np.nextafter(rest+self.extension(f,inds),-np.inf))
  if len(masks)<self.p:ex.append(np.full(len(inds),start))
  mins=np.min(ex,axis=0);v=int(mins.argmax());lower=max(lb,float(mins[v]))
  if mins[v]-start<self.eps:v=int(self.D[np.ix_(inds,sel)].min(axis=1).argmax())if sel else 0
  i=int(inds[v]);newrem=remaining^(1<<i);children=[]
  for j in range(len(masks)+(len(masks)<self.p)):
   nm=list(masks)
   if j==len(nm):nm.append(1<<i);bound=start
   else:nm[j]|=1<<i;bound=sumdown([f[0]for k,f in enumerate(fits)if k!=j]+[self.fit(nm[j])[0]])
   children.append((max(lower,bound),tuple(nm),newrem))
  return lower,children
 def run(self):
  start=time.perf_counter();self.deadline=start+self.limit;self.warm();counter=itertools.count();i=int(self.D.max(axis=1).argmax());heap=[(self.global_lower,next(counter),(1<<i,),((1<<self.n)-1)^(1<<i))];closed=math.inf
  while heap and time.perf_counter()<self.deadline:
   lb,_,masks,remaining=heapq.heappop(heap);self.nodes+=1
   if lb>=self.ub-self.eps:closed=min(closed,lb);continue
   if not remaining:self.update(masks);closed=min(closed,lb);continue
   lower,ch=self.children(masks,remaining,lb)
   if lower>=self.ub-self.eps:closed=min(closed,lower);continue
   for bound,nm,rem in ch:
    if bound>=self.ub-self.eps:closed=min(closed,bound)
    else:heapq.heappush(heap,(bound,next(counter),nm,rem))
  L=min(self.ub,closed,heap[0][0]if heap else math.inf);return dict(mode='bestfirst',status='interval_complete'if not heap else 'timelimit',elapsed=time.perf_counter()-start,nodes=self.nodes,frontier=len(heap),primal=self.ub,dual=L,gap=(self.ub-L)/max(1e-12,self.ub),centers=self.best[0].tolist(),radii=self.best[1].tolist(),upper_exact_numerator=self.upper_exact.numerator,upper_exact_denominator=self.upper_exact.denominator)

if __name__=='__main__':
 from pathlib import Path
 from sklearn.metrics import roc_auc_score
 from scipy.spatial.distance import cdist
 for name in ['synthetic','wine','seeds','heart','ionosphere','segment']:
  d=Path('author_source/Data')if name=='synthetic'else Path('author_source/RDB/Data_'+name);cont=.2 if name=='synthetic'else .05;f=next(d.glob(f'data_train_*_{cont}_1.npy'));X=np.load(f).T;t=next(d.glob(f'data_test_*_{cont}_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1
  r=BestFirst(X,.1,3,limit=12).run();r.update(dataset=name,n=len(X),p=3,C=.1,contamination=cont,origin=str(f),auc=float(roc_auc_score(y,(cdist(T,np.array(r['centers']),'sqeuclidean')-np.array(r['radii'])).min(axis=1))));print(name,r['status'],r['gap'],r['auc'],r['elapsed'],r['frontier'],flush=True)
  with open('bestfirst_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
