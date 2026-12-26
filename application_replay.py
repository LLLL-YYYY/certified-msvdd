"""Descriptive fixed-parameter anomaly scores on original rep1 test sets.
Compare prior early feasible solution with cumulative strict optimizer on same
model. Neither selects parameters on test data. No predictive SOTA claim.
"""
import json,math
from pathlib import Path
from hashlib import sha256
from sklearn.metrics import roc_auc_score,average_precision_score
from kernel_guarded import scores
import numpy as np
rows=json.load(open('phase5_combined_kernel_intervals.json'))['rows']
prior={r['dataset']:r for r in map(json.loads,open('kernel_pilot.jsonl'))}
exact={}
for name in ['scip_kernel_full_results.jsonl','profile_mass_long_results.jsonl','profile_mass_results.jsonl','kernel_adaptive_core_results.jsonl','hires_upper_results.jsonl']:
 for r in map(json.loads,open(name)):
  if 'beta_witnesses' not in r or 'primal' not in r and 'upper' not in r:continue
  d=r['dataset'];target=next((x for x in rows if x['dataset']==d),None)
  if target is None:continue
  u=r.get('primal',r.get('upper'))
  if abs(u-target['upper'])>1e-12:continue
  if d in ['BCWO','segment'] and name!='hires_upper_results.jsonl':continue
  exact[d]=(r,name)
out=[]
for t in rows:
 d=t['dataset'];r0=prior[d];r1,name=exact[d];f=Path(r0['origin']);X=np.load(f).T;Tf=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(Tf).T;y=np.load(str(Tf).replace('data_test','clust_test'))==-1
 def eval_score(r):
  b=np.zeros((len(r['beta_witnesses']),len(X)))
  for j,w in enumerate(r['beta_witnesses']):b[j,w['indices']]=np.array(w['weights'])/w['denominator']
  s=scores(X,T,dict(centers=b,radii=r['radii'],sigma=r['sigma']))
  return float(roc_auc_score(y,s)),float(average_precision_score(y,s))
 a,b=eval_score(r0);c,e=eval_score(r1)
 row=dict(dataset=d,train_n=len(X),test_n=len(T),test_pos=int(y.sum()),C=.1,p=2,sigma=r0['sigma'],early_upper=r0['primal'],strict_upper=t['upper'],early_auc=a,strict_auc=c,early_ap=b,strict_ap=e,test_sha256=sha256(Tf.read_bytes()).hexdigest(),strict_source=name)
 out.append(row);print(row,flush=True)
json.dump(out,open('application_replay.json','w'),indent=2)
