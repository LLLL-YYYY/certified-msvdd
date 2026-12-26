"""Same nested core method but uses exact profile mass to solve subproblems.
No free prior bounds; all 18 seconds are fresh. Use smallest core with farthest
anchors, expand by actual training violations; full upper audited rationals."""
import numpy as np,time,math,json
from scipy.spatial.distance import cdist
from core_guarded import full_upper
from profile_mass_linear import ProfileLinear
from guarded import Guarded,up

def run(X,C,p,limit=18,initial=12,batch=4):
 st=time.perf_counter();n=len(X);D=cdist(X,X,'sqeuclidean');index=[int(D.max(axis=1).argmax())]
 for _ in range(min(initial,n)-1):
  a=D[:,index].min(axis=1);a[index]=-1;index.append(int(a.argmax()))
 g=Guarded(X,C,p,limit=limit);g.warm();ub=g.ub;best=(g.best[0],g.best[1],g.upper_exact);lb=0.;logs=[]
 while time.perf_counter()-st<limit:
  rem=limit-(time.perf_counter()-st)
  if rem<.05:break
  r=ProfileLinear(X[index],C,p,limit=rem,fast=True).run();lb=max(lb,r['dual']);cs=np.array(r['centers']);R=np.array(r['radii']);obj=full_upper(X,cs,R,C);u=up(obj)
  if u<ub:ub=u;best=cs,R,obj
  logs.append(dict(core=list(index),status=r['status'],lower=r['dual'],upper=r['primal'],full_upper=u,full_lower=lb,nodes=r['nodes'],elapsed=time.perf_counter()-st))
  if ub-lb<=1e-6*max(1,ub)or len(index)==n or r['status']=='timelimit':break
  score=(cdist(X,cs,'sqeuclidean')-R).min(axis=1);score[index]=-np.inf;idx=np.argsort(-score,kind='stable');index.extend([int(i)for i in idx if i not in index][:min(batch,n-len(index))])
 return dict(mode='core_profile_mass_fast',primal=ub,dual=lb,gap=(ub-lb)/max(1e-12,ub),elapsed=time.perf_counter()-st,status='interval_target'if ub-lb<=1e-6*max(1,ub)else 'interval_open',centers=best[0].tolist(),radii=best[1].tolist(),upper_exact_numerator=best[2].numerator,upper_exact_denominator=best[2].denominator,iterations=logs)
if __name__=='__main__':
 for q in map(json.loads,open('core_results.jsonl')):
  if q['p']!=3:continue
  X=np.load(q['origin']).T;r=run(X,q['C'],3);r.update(dataset=q['dataset'],n=len(X),p=3,C=q['C'],origin=q['origin'],contamination=q['contamination'],old_gap=q['gap'],old_lower=q['dual']);print(r['dataset'],r['status'],r['gap'],r['elapsed'],flush=True)
  with open('core_profile_mass_fast_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
