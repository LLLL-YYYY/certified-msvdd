"""A posteriori prefix-cover proof for the two difficult full kernel instances.
This is an independent cumulative certification pass, not a timed competitor.
Every pruned prefix records a feasible sparse dual witness; a separate verifier
checks coverage and reconstructs rational lower bounds without optimizer fits.
"""
import json,time,hashlib,math,gzip
from pathlib import Path
from fractions import Fraction as Fr
import numpy as np
from guarded import Q,G,sumdown
from kernel_guarded import KernelGuarded,rbf_grids
from padded_projection import padded

def make(r,prior,limit=120):
 X=np.load(r['origin']).T;n=len(X);sigma=r['sigma'];C=r['C'];g=KernelGuarded(X,C,2,sigma,limit=limit);order=next((l['core']for l in reversed(prior['logs'])if len(l['core'])==n),None);assert order is not None and sorted(order)==list(range(n))
 target=Fr(str(r['lower']))-Fr(1,10**9);targetf=float(target)
 # known same-objective lower from a prior run is a TARGET only; not used in bound evaluation.
 st=time.perf_counter();stack=[('0',(1<<order[0],0))];cache={};closed=[];nodes=0;failed=[]
 while stack and time.perf_counter()-st<limit:
  pre,m=stack.pop();nodes+=1;fs=[g.fit(s)for s in m];ids=[f[4]for f in fs];fvals=[f[0]for f in fs]
  lo=max(sumdown(fvals),padded(g.Dlo,ids,fvals,g.kmin,cache))
  if math.isinf(lo) or lo>=targetf:
   ws=[]
   for f in fs:
    z=g.quant(f[5]);ws.append([[int(i),int(a)]for i,a in zip(f[4],z)if a])
   closed.append(dict(prefix=pre,bound=None if math.isinf(lo) else lo,infeasible=math.isinf(lo),weights=ws))
  elif len(pre)==n:
   failed.append(dict(prefix=pre,bound=lo));break
  else:
   i=order[len(pre)]
   # Prior solution is only a traversal ordering, never required for validity.
   prev=int(r['assignment_masks'][0]);likely=0 if prev>>i&1 else 1
   for j in (1-likely,likely):
    nm=list(m);nm[j]|=1<<i;stack.append((pre+str(j),tuple(nm)))
 header=dict(dataset=r['dataset'],origin=r['origin'],n=n,C=C,sigma=sigma,grid=G,mass_denominator=Q,k=g.kmin,order=order,target_numerator=target.numerator,target_denominator=target.denominator,source_sha256=hashlib.sha256(Path(r['origin']).read_bytes()).hexdigest(),Dlo_sha256=hashlib.sha256(g.Dlo.astype('<i8').tobytes()).hexdigest(),nodes=nodes,closed=len(closed),open_count=len(stack),failed=failed,elapsed=time.perf_counter()-st)
 path=Path('proof_ledger_'+r['dataset']+'.json.gz')
 with gzip.open(path,'wt')as o:json.dump(dict(header=header,closed=closed,open=[p for p,_ in stack]),o,separators=(',',':'))
 print(r['dataset'],header['nodes'],header['closed'],header['open_count'],header['failed'],header['elapsed'],path.stat().st_size,flush=True)
 return header
if __name__=='__main__':
 import sys
 rows=list(map(json.loads,open('hires_upper_results.jsonl')));prior={r['dataset']:r for r in map(json.loads,open('padded_projection_fast_results.jsonl'))}
 for r in rows:make(r,prior[r['dataset']],float(sys.argv[1])if len(sys.argv)>1 else 120)
