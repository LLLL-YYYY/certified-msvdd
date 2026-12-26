"""Kernel p=2 exact size-profile frontier + simultaneous conditional dual extension.
Both anchor-group cardinality orientations covered; upper witnesses remain feasible.
"""
from fractions import Fraction as Fr
import numpy as np,time,math,itertools,heapq,json
from guarded import G,Q,down,sumdown
from occupancy_lower import H,binary,cost_table,profile_lower
from conditional_mass import prepare,cost_options
from weighted_future import extra_options
from kernel_guarded import KernelGuarded,scores

def profile_bounds(D,ids,weights,U,sizes,C,full_mass=True,weighted=False):
 a,b=map(len,ids);s1,s2=sizes;r1=s1-a;r2=s2-b;r=len(U)
 if min(r1,r2)<0 or r1+r2!=r:return float('inf')
 if not r:return 0.
 U=np.asarray(U,dtype=int);cap=int(Fr(str(C))*Q)
 # Uniform conditional row capacity bound for the same fixed profile.
 P=np.column_stack([np.zeros(len(D),np.int64),np.cumsum(np.sort(D[:,U],axis=1),axis=1,dtype=np.int64)]);M=[D[:,v].sum(axis=1,dtype=np.int64)for v in ids]
 q1=M[0]+P[:,r1];q2=M[1]+P[:,r2];assert max(int(q1.max()),int(q2.max()))*H<2**63
 c1=q1*H//(2*s1*s1*G);c2=q2*H//(2*s2*s2*G);val=int(c1[ids[0]].sum()+c2[ids[1]].sum())+binary(c1[U],c2[U],r1)
 if not full_mass:return max(0,down(Fr(val,H)))
 # Conditional multi-point witness allocation over all remaining points. P[U,r]
 # includes a self-zero only for unassigned candidate (correct row-sum lower).
 pp=P[U];o1=cost_options(prepare(D,ids[0],U,weights[0]),pp,r1,cap);o2=cost_options(prepare(D,ids[1],U,weights[1]),pp,r2,cap)
 if weighted and len(U)<=64:
  o1+=extra_options(D,ids[0],U,weights[0],r1,cap);o2+=extra_options(D,ids[1],U,weights[1],r2,cap)
 for a,x in o1:
  for b,y in o2:val=max(val,a+b+binary(x,y,r1))
 return max(0,down(Fr(val,H)))

class ProfileMass(KernelGuarded):
 def __init__(self,*a,mass=True,weighted=False,**kw):super().__init__(*a,**kw);self.mass=mass;self.weighted=weighted
 def run(self):
  assert self.p==2 and self.kmin>0;st=time.perf_counter();self.deadline=st+self.limit;self.warm();n=self.n;A=cost_table(self.Dlo,self.C);i=int(self.D.max(axis=1).argmax());counter=itertools.count();allmask=(1<<n)-1;heap=[];closed=math.inf;rootvals=[];profcalls=0;requeued=0
  # Sorted sizes are not enough when the anchor must belong to group 0: cover BOTH orientations.
  for s in range(self.kmin,n-self.kmin+1):
   sizes=(s,n-s);lb=max(0,down(Fr(profile_lower(A,sizes),H)));rootvals.append(lb);heapq.heappush(heap,(lb,-1,next(counter),(1<<i,0),allmask^(1<<i),sizes,False))
  while heap and time.perf_counter()<self.deadline:
   lb,nd,_,masks,rem,sizes,done=heapq.heappop(heap);self.nodes+=1
   if lb>=self.ub-self.eps:closed=min(closed,lb);continue
   if not rem:self.update(masks);closed=min(closed,lb);continue
   f,b,_=self.state(masks);lb=max(lb,b);ids=[v[4]for v in f];U=np.array([i for i in range(n)if rem>>i&1],int)
   if not done:
    mass=[sizes[j]-len(ids[j])for j in range(2)]
    ww=[self.quant(v[5])for v in f];bound=self.bound(ids,ww,U,sizes,masks,rem) if hasattr(self,"bound") else profile_bounds(self.Dlo,ids,ww,U,sizes,self.C,self.mass,self.weighted);lb=max(lb,bound);profcalls+=1
    if lb>=self.ub-self.eps:closed=min(closed,lb);continue
    if heap and lb>heap[0][0]+self.eps:heapq.heappush(heap,(lb,nd,next(counter),masks,rem,sizes,True));requeued+=1;continue
   ex=[]
   for j,x in enumerate(f):
    if masks[j].bit_count()==sizes[j]:ex.append(np.full(len(U),math.inf));continue
    rest=sumdown(v[0]for k,v in enumerate(f)if k!=j);ex.append(np.nextafter(rest+self.extension(x,U),-np.inf))
   mins=np.min(ex,axis=0);lb=max(lb,float(mins.max()));
   if lb>=self.ub-self.eps:closed=min(closed,lb);continue
   if hasattr(self,"choose_point"):
    v=self.choose_point(U,masks,ids,ex,mins,b)
   elif masks[1]==0:v=int(self.D[np.ix_(U,ids[0])].min(axis=1).argmax())
   else:
    diff=np.abs(ex[0]-ex[1]);diff=np.where(np.isfinite(diff),diff,0);v=int(np.argmax(diff+.25*(mins-b)))
   i=int(U[v]);nr=rem^(1<<i)
   for j in range(2):
    if masks[j].bit_count()==sizes[j]:continue
    nm=list(masks);nm[j]|=1<<i;bl=max(lb,sumdown([f[k][0]for k in range(2)if k!=j]+[self.fit(nm[j])[0]]))
    if bl>=self.ub-self.eps:closed=min(closed,bl)
    else:heapq.heappush(heap,(bl,nd-1,next(counter),tuple(nm),nr,sizes,False))
  L=min(self.ub,closed,heap[0][0]if heap else math.inf);return dict(mode='profile_weighted'if self.weighted else ('profile_mass'if self.mass else 'profile_uniform'),status='interval_complete'if not heap else 'timelimit',elapsed=time.perf_counter()-st,nodes=self.nodes,frontier=len(heap),profile_calls=profcalls,requeued=requeued,root_lower=min(rootvals),primal=self.ub,dual=L,gap=(self.ub-L)/max(1e-12,self.ub),centers=self.best[0].tolist(),radii=self.best[1].tolist(),minimum_size=self.kmin,beta_witnesses=self.best_witness,assignment_masks=[str(v)for v in self.best[2]],sigma=self.sigma,upper_exact_numerator=self.upper_exact.numerator,upper_exact_denominator=self.upper_exact.denominator)
if __name__=='__main__':
 from pathlib import Path
 from sklearn.metrics import roc_auc_score
 from kernel_guarded import rbf_grids
 for q in map(json.loads,open('kernel_pilot.jsonl')):
  f=Path(q['origin']);X=np.load(f).T;t=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1;st=time.perf_counter();grid=rbf_grids(X,q['sigma']);gt=time.perf_counter()-st
  for mass in [False,True]:
   r=ProfileMass(X,q['C'],q['p'],q['sigma'],limit=8,grids=grid,mass=mass).run();r.update(dataset=q['dataset'],n=len(X),p=q['p'],C=q['C'],origin=str(f),grid_elapsed=gt,total_elapsed=r['elapsed']+gt,auc=float(roc_auc_score(y,scores(X,T,r))));print(r['dataset'],r['mode'],r['status'],r['gap'],r['auc'],r['total_elapsed'],flush=True)
   with open('profile_mass_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
