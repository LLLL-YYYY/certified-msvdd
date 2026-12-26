"""Guarded branch refinement: group cover lookahead for empty sphere slots.
At each node evaluate all feasible assignments of a fixed farthest-first group.
"""
import numpy as np,time,math
from guarded import Guarded,sumdown
class GroupGuarded(Guarded):
 def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.group_nodes=0
 def group(self,masks,remaining,chosen,k):
  # canonical unlabeled new-sphere allocation; at most p total.
  if k==len(chosen):return [(sumdown(self.fit(s)[0] for s in masks),masks)]
  i=int(chosen[k]);res=[]
  for j in range(len(masks)+(len(masks)<self.p)):
   nm=list(masks)
   if j==len(nm):nm.append(1<<i)
   else:nm[j]|=1<<i
   res+=self.group(nm,remaining,chosen,k+1)
  return res
 def visit(self,masks,remaining,lb):
  if time.perf_counter()>self.deadline:self.open+=1;self.tree_lb=min(self.tree_lb,lb);return
  if lb>=self.ub-self.eps:self.tree_lb=min(self.tree_lb,lb);return
  if len(masks)<self.p and remaining.bit_count()>=2:
   # choose q+1 points to prevent remaining empty spheres from masking the next-point bound.
   fits,lb,_=self.state(masks);self.nodes+=1;self.group_nodes+=1
   if lb>=self.ub-self.eps:self.tree_lb=min(self.tree_lb,lb);return
   inds=np.array([i for i in range(self.n) if remaining>>i&1],dtype=int);sel=[i for f in fits for i in f[4]]
   chosen=[]
   for _ in range(min(len(inds),self.p-len(masks)+1)):
    ss=sel+chosen;d=self.D[np.ix_(inds,ss)].min(axis=1);d[np.isin(inds,chosen)]=-1;chosen.append(int(inds[d.argmax()]))
   children=self.group(masks,remaining,chosen,0);rest=remaining
   for i in chosen:rest^=1<<i
   for bound,nm in sorted(children,key=lambda v:v[0]):self.visit(nm,rest,max(lb,bound))
  else:super().visit(masks,remaining,lb)
 def run(self):
  r=super().run();r['mode']='group_guarded';r['group_nodes']=self.group_nodes;return r
if __name__=='__main__':
 from pathlib import Path
 import json
 from sklearn.metrics import roc_auc_score
 from scipy.spatial.distance import cdist
 for name in ['synthetic','iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']:
  d=Path('author_source/Data') if name=='synthetic' else Path('author_source/RDB/Data_'+name);contam=.2 if name=='synthetic' else .05
  f=next(d.glob(f'data_train_*_{contam}_1.npy'));X=np.load(f).T;t=next(d.glob(f'data_test_*_{contam}_1.npy'));T=np.load(t).T;yt=np.load(str(t).replace('data_test','clust_test'))==-1
  s=time.perf_counter();r=GroupGuarded(X,.1,3,limit=18).run();r.update(dataset=name,C=.1,p=3,n=len(X),contamination=contam,total_elapsed=time.perf_counter()-s,origin=str(f));r['auc']=float(roc_auc_score(yt,(cdist(T,np.array(r['centers']),'sqeuclidean')-np.array(r['radii'])).min(axis=1)))
  print(name,r['status'],r['gap'],r['total_elapsed'],r['auc'],flush=True)
  with open('group_results.jsonl','a') as o:o.write(json.dumps(r)+'\n')
