"""Same-instance isolated median timing and exact-vs-numerical bounds.
Commercial results are restricted 18-row slices, not full datasets."""
import json,statistics,math
from pathlib import Path
from collections import defaultdict
R=list(map(json.loads,open('gurobi_strict_small_results.jsonl')));assert len(R)==144
P=defaultdict(dict)
for r in R:
 key=(r['dataset'],r['C'],r['timing_rep']);assert r['comparison']not in P[key];P[key][r['comparison']]=r
assert len(P)==48 and all(set(v)=={'ours','direct','shared'}for v in P.values())
G=defaultdict(list);flags=[]
for k,v in P.items():
 a=v['ours']
 for m in ['direct','shared']:
  b=v[m];assert a['data_sha256']==b['data_sha256'] and a['sigma']==b['sigma'] and a['n']==b['n'] and a['C']==b['C']
  assert math.isfinite(b['primal']) and math.isfinite(b['dual'])
  if b['primal']<a['dual']-1e-6 or b['dual']>a['primal']+1e-6:flags.append(dict(key=k,method=m,ours=[a['dual'],a['primal']],reference=[b['dual'],b['primal']]))
 G[k[:2]].append(v)
out={'rows':len(R),'configurations':len(G),'repetitions':3,'candidate_computational_closure':sum(v['ours']['status']=='interval_complete'for v in P.values()),'candidate_relative_closure':sum((v['ours']['primal']-v['ours']['dual'])/v['ours']['primal']<=1e-6 for v in P.values()),'interval_discrepancies_above_1e6':flags}
for m in ['direct','shared']:
 ratios=[];wins=0;times=[]
 for k,v in G.items():
  a=statistics.median(r['ours']['total_elapsed']for r in v);b=statistics.median(r[m]['total_elapsed']for r in v);ratios.append(b/a);wins+=b>a;times.append(dict(dataset=k[0],C=k[1],candidate_median_seconds=a,reference_median_seconds=b,ratio=b/a))
 out[m]=dict(numerical_optima=sum(v[m]['status']==2 for v in P.values()),median_speed_ratio=statistics.median(ratios),candidate_faster_configs=wins,min_ratio=min(ratios),max_ratio=max(ratios),mean_candidate_median_seconds=statistics.mean(t['candidate_median_seconds']for t in times),mean_reference_median_seconds=statistics.mean(t['reference_median_seconds']for t in times),max_abs_objective_diff=max(abs(v[m]['primal']-v['ours']['primal'])for v in P.values()),configurations=times)
Path('commercial_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
