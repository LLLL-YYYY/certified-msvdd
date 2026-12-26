"""Additional complete prefix proofs for the six smaller original kernel
instances; cumulative target-specific and not a timed benchmark."""
import json,math
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from proof_ledger import make
targets=json.load(open('phase5_combined_kernel_intervals.json'))['rows']
for t in targets:
 name=t['dataset'];out=Path('proof_ledger_'+name+'.json.gz')
 if name in ['BCWO','segment']or out.exists():continue
 source=None
 for f in ['scip_kernel_full_results.jsonl','profile_mass_long_results.jsonl','profile_mass_results.jsonl','kernel_adaptive_core_results.jsonl']:
  for r in map(json.loads,open(f)):
   if r.get('dataset')==name and 'beta_witnesses'in r and abs(r.get('primal',100)-t['upper'])<=1e-12:source=r;break
  if source is not None:break
 assert source is not None,name
 X=np.load(source['origin']).T;n=len(X);sig=source['sigma'];D=2*(-np.expm1(-cdist(X,X,'sqeuclidean')/sig));W=np.array(source['centers']);order=[];ranks=[np.argsort(-W[j],kind='stable')for j in range(2)]
 for pos in range(n):
  for j in range(2):
   i=int(ranks[j][pos])
   if W[j,i]>0 and i not in order:order.append(i)
 while len(order)<n:
  a=D[:,order].min(axis=1)if order else D.max(axis=1);a[order]=-1;order.append(int(a.argmax()))
 source['lower']=t['upper']*(1-9.8e-7) if name=='iris' else t['lower'];make(source,dict(logs=[dict(core=order)]),45)
