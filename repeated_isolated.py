"""Three predeclared full training-size regimes (41,71,312), three isolated paired
repetitions, alternating execution order. Solver cap 8 sec, all preprocessing and
 shared grid duration recorded. No parallel jobs in this script. Not a speedup
 on unsolved cases. Same RBF C/p/sigma model and baseline start."""
import json,time,numpy as np
from pathlib import Path
from kernel_guarded import rbf_grids
from conditional_core_table import CoreTableSolver
from scip_kernel_full import baseline
if __name__=='__main__':
 for rep in [1,2,3]:
  for q in map(json.loads,open('kernel_pilot.jsonl')):
   if q['dataset']not in ['wine','ionosphere','segment']:continue
   X=np.load(q['origin']).T;st=time.perf_counter();g=rbf_grids(X,q['sigma']);gt=time.perf_counter()-st
   for mode in (['ours','scip']if rep%2==1 else ['scip','ours']):
    r=CoreTableSolver(X,q['C'],2,q['sigma'],limit=8,grids=g).run()if mode=='ours'else baseline(X,q['C'],q['sigma'],g,limit=8);r.update(dataset=q['dataset'],rep=rep,n=len(X),p=2,C=q['C'],sigma=q['sigma'],origin=q['origin'],grid_elapsed=gt,total_elapsed=r['elapsed']+gt);print(rep,r['dataset'],r['mode'],r['status'],r['gap'],r['total_elapsed'],flush=True)
    with open('repeated_isolated_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
