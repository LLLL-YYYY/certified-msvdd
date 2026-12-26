"""Independent higher-resolution feasible upper replay for same kernel and C.
Does not tighten prior certified lower through rescaling or change the problem."""
import json,numpy as np
from fractions import Fraction as Fr
import guarded,kernel_guarded
from kernel_guarded import KernelGuarded
G=2**25
guarded.G=G;kernel_guarded.G=G
for r in map(json.loads,open('padded_leaf_replay_results.jsonl')):
 if r['source']!='padded_projection_fast_results.jsonl':continue
 X=np.load(r['origin']).T;g=KernelGuarded(X,r['C'],2,r['sigma'],limit=5);g.update([int(s)for s in r['assignment_masks']]);n=len(X)
 assert g.ub>=r['dual']
 # Independently reconstruct using exact Fraction bounds and replay new grid.
 check=Fr(0);masks=[int(s)for s in g.best[2]]
 for j,w in enumerate(g.best_witness):
  ix,wg,den=w['indices'],w['weights'],w['denominator'];assert set(ix)=={i for i in range(n)if masks[j]>>i&1} and sum(wg)==den and all(0<=Fr(v,den)<=Fr(str(r['C']))for v in wg)
  R=Fr(float(g.best[1][j]));check+=R
  num=sum(int(g.Dlo[i,h])*u*v for i,u in zip(ix,wg)for h,v in zip(ix,wg))
  for i in ix:
   dd=Fr(sum(int(g.Dhi[i,h])*v for h,v in zip(ix,wg)),G*den)-Fr(num,2*G*den*den)
   check+=Fr(str(r['C']))*max(Fr(0),dd-R)
 assert check<=g.upper_exact and float(g.upper_exact)<=g.ub
 z=dict(dataset=r['dataset'],origin=r['origin'],n=n,p=2,C=r['C'],sigma=r['sigma'],lower_source=r['source'],old_upper=r['primal'],lower=r['dual'],upper=g.ub,gap=(g.ub-r['dual'])/g.ub,grid=G,upper_exact_numerator=g.upper_exact.numerator,upper_exact_denominator=g.upper_exact.denominator,minimum_size=g.kmin,beta_witnesses=g.best_witness,assignment_masks=[str(s)for s in g.best[2]],radii=g.best[1].tolist())
 print(z['dataset'],z['gap'],z['upper'],z['lower'],flush=True)
 with open('hires_upper_results.jsonl','a')as o:o.write(json.dumps(z)+'\n')
