"""Independently verify full projected leaf masks and reconstruct rigorous
feasible upper without treating a lower witness as a primal solution."""
from kernel_guarded import KernelGuarded
import json,numpy as np
from pathlib import Path
for f in ['padded_projection_fast_results.jsonl','adaptive_padded_projection_results.jsonl']:
 if not Path(f).exists():continue
 for r in map(json.loads,open(f)):
  X=np.load(r['origin']).T;n=len(X);g=KernelGuarded(X,r['C'],2,r['sigma'],limit=10);g.update([int(x)for x in r['assignment_masks']])
  for l in r['logs']:
   if len(l['core'])!=n or not l.get('minimum_leaf_masks'):continue
   m=[int(x)for x in l['minimum_leaf_masks']];assert len(m)==2 and not (m[0]&m[1]) and m[0]|m[1]==(1<<n)-1
   if min(v.bit_count()for v in m)<g.kmin:continue
   g.update(m)
  z=dict(dataset=r['dataset'],source=f,old_upper=r['primal'],primal=g.ub,dual=r['dual'],gap=(g.ub-r['dual'])/g.ub,assignment_masks=[str(x)for x in g.best[2]],beta_witnesses=g.best_witness,radii=g.best[1].tolist(),upper_exact_numerator=g.upper_exact.numerator,upper_exact_denominator=g.upper_exact.denominator,C=r['C'],p=2,sigma=r['sigma'],origin=r['origin'],n=n)
  assert z['dual']<=z['primal'];print(z['dataset'],z['source'],z['gap'],z['primal'],flush=True)
  with open('padded_leaf_replay_results.jsonl','a')as o:o.write(json.dumps(z)+'\n')
