"""Cached exact uniform+multi-mass profile bound. Same mathematical certificate
as Phase03 ProfileMass, native int128 row arithmetic only reduces cost."""
import numpy as np,time,json,collections
from fractions import Fraction as Fr
from guarded import G,Q,down
from occupancy_lower import H,binary
from conditional_mass import prepare
from fast_mass import fast_options
from profile_mass_kernel import ProfileMass
from kernel_guarded import rbf_grids,scores
class Cache:
 def __init__(self,n):self.n=n;self.d=collections.OrderedDict();self.hits=0;self.misses=0
 def get(self,key,make):
  if key in self.d:self.hits+=1;self.d.move_to_end(key);return self.d[key]
  self.misses+=1;v=make();self.d[key]=v
  if len(self.d)>self.n:self.d.popitem(last=False)
  return v
class FastProfileMass(ProfileMass):
 def __init__(self,*a,**kw):super().__init__(*a,**kw);self.pc=Cache(64 if self.n<150 else 24);self.mc=Cache(4096);self.oc=Cache(4096);self.cap_exact=int(Fr(str(self.C))*Q)
 def bound(self,ids,weights,U,sizes,masks,rem):
  r=len(U);r1=sizes[0]-len(ids[0]);r2=sizes[1]-len(ids[1]);D=self.Dlo
  if min(r1,r2)<0 or r1+r2!=r:return float('inf')
  if r==0:return 0.
  P=self.pc.get(rem,lambda:np.column_stack([np.zeros(self.n,np.int64),np.cumsum(np.sort(D[:,U],axis=1),axis=1,dtype=np.int64)]))
  M=[self.mc.get(s,lambda i=i:D[:,ids[i]].sum(axis=1,dtype=np.int64))for i,s in enumerate(masks)]
  q1=M[0]+P[:,r1];q2=M[1]+P[:,r2];assert max(int(q1.max()),int(q2.max()))*H<2**63
  c1=q1*H//(2*sizes[0]*sizes[0]*G);c2=q2*H//(2*sizes[1]*sizes[1]*G);val=int(c1[ids[0]].sum()+c2[ids[1]].sum())+binary(c1[U],c2[U],r1)
  if self.mass:
   o=[]
   for j,k in enumerate((r1,r2)):
    key=(masks[j],rem,k,weights[j].tobytes())
    v=self.oc.get(key,lambda j=j,k=k:fast_options(prepare(D,ids[j],U,weights[j]),P[U],k,self.cap_exact));o.append(v)
   for a,x in o[0]:
    for b,y in o[1]:val=max(val,a+b+binary(x,y,r1))
  return max(0,down(Fr(val,H)))
 def run(self):
  r=super().run();r['mode']='fast_profile_mass';r['cache']={'prefix_hits':self.pc.hits,'prefix_misses':self.pc.misses,'mass_hits':self.oc.hits,'mass_misses':self.oc.misses};return r
if __name__=='__main__':
 from pathlib import Path
 from sklearn.metrics import roc_auc_score
 for q in map(json.loads,open('kernel_pilot.jsonl')):
  f=Path(q['origin']);X=np.load(f).T;t=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1;st=time.perf_counter();g=rbf_grids(X,q['sigma']);gt=time.perf_counter()-st;r=FastProfileMass(X,q['C'],q['p'],q['sigma'],limit=8,grids=g).run();r.update(dataset=q['dataset'],n=len(X),p=q['p'],C=q['C'],origin=str(f),grid_elapsed=gt,total_elapsed=r['elapsed']+gt,auc=float(roc_auc_score(y,scores(X,T,r))));print(r['dataset'],r['status'],r['gap'],r['auc'],r['total_elapsed'],flush=True)
  with open('fast_profile_mass_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
