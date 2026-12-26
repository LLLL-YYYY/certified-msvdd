"""Complete eight matched full training configurations. Verify every upper."""
import json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from guarded import G
from kernel_guarded import rbf_grids
from panel_upper_replay import evaluate
d=defaultdict(dict)
for r in map(json.loads,Path('reviewer_benders_results.jsonl').read_text().splitlines()):
 assert r['comparison'] not in d[r['dataset']];d[r['dataset']][r['comparison']]=r
assert len(d)==8 and all(set(v)=={'candidate','benders'}for v in d.values())
out=[]
for name,v in d.items():
 a,b=v['candidate'],v['benders']
 for fld in ['n','p','C','sigma','origin','data_sha256','source_sha256','search_budget']:assert a[fld]==b[fld]
 f=Path(a['origin']);assert hashlib.sha256(f.read_bytes()).hexdigest()==a['source_sha256']
 X=np.load(f).T;assert hashlib.sha256(X.astype('<f8').tobytes()).hexdigest()==a['data_sha256']
 grid=rbf_grids(X,a['sigma'])
 evaluate(a,*grid,G);evaluate(b,*grid,G)
 u=min(a['primal'],b['primal']);al=max(0,a['dual']);bl=max(0,b['dual'])
 assert al<=u+1e-6 and bl<=u+1e-6
 out.append(dict(dataset=name,candidate_ub=a['primal'],candidate_lb=al,reference_ub=b['primal'],reference_lb=bl,common_upper=u,candidate_gap=(u-al)/u,reference_gap=(u-bl)/u,candidate_seconds=a['total_elapsed'],reference_seconds=b['total_elapsed'],candidate_complete=(a['primal']-al)/a['primal']<=1e-6,reference_numerical_gap_met=b['status']=='numerical_gap_met',reference_cuts=b['cuts'],reference_iterations=b['iterations'],upper_replay_both=True))
s=dict(n=len(out),wins=sum(x['candidate_lb']>x['reference_lb']+1e-9 for x in out),ties=sum(abs(x['candidate_lb']-x['reference_lb'])<=1e-9 for x in out),losses=sum(x['candidate_lb']<x['reference_lb']-1e-9 for x in out),candidate_mean_gap=float(np.mean([r['candidate_gap']for r in out])),reference_mean_gap=float(np.mean([r['reference_gap']for r in out])),candidate_time=float(np.mean([r['candidate_seconds']for r in out])),reference_time=float(np.mean([r['reference_seconds']for r in out])),candidate_complete=sum(x['candidate_complete']for x in out),reference_complete=sum(x['reference_numerical_gap_met']for x in out),upper_replay_count=2*len(out),rows=out)
Path('reviewer_benders_summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
