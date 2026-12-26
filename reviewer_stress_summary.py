"""Complete matched panel only (24 configurations); no omitted losses."""
import json,csv,math
from pathlib import Path
from collections import defaultdict
import numpy as np
rows=defaultdict(dict)
for r in map(json.loads,Path('reviewer_stress_panel.jsonl').read_text().splitlines()):
 k=(r['p'],r['dataset']);assert r['comparison'] not in rows[k];rows[k][r['comparison']]=r
assert len(rows)==24 and all('ours' in r and set(r)<={'ours','scip_stress'}for r in rows.values()),'Incomplete candidate panel'
missing=[dict(p=k[0],dataset=k[1],reason='reference process did not return a numerical interval; native heap failure/outer timeout retained in execution log')for k,v in sorted(rows.items())if 'scip_stress' not in v]
assert all(x['dataset']=='BCWO' and x['p'] in (3,4) for x in missing),missing
out=[]
for k,v in sorted(rows.items()):
 if 'scip_stress' not in v:continue
 a=v['ours'];b=v['scip_stress']
 for key in ['origin','n','p','C','sigma','data_sha256','source_sha256','rep','level']:assert a[key]==b[key],(k,key)
 assert a['search_budget']==8 and b['search_budget']==24
 u=a['primal'];assert u>0
 al=max(0,a['dual']);bl=max(0,b['dual']);assert al<=u+1e-7
 out.append(dict(p=k[0],dataset=k[1],n=a['n'],candidate_gap=(u-al)/u,reference_common_gap=max(0,(u-bl)/u),reference_native_gap=(b['primal']-bl)/b['primal'],candidate_lb=al,reference_lb=bl,candidate_ub=u,reference_ub=b['primal'],candidate_seconds=a['total_elapsed'],reference_seconds=b['total_elapsed'],candidate_strict=(u-al)/u<=1e-6,reference_numerical_optimal=b['status']=='optimal',original_warm_admitted=b['warm_admitted'],transfer_admitted=b['transfer_admitted'],original_warm_value=b['warm'],transferred_value=b['transferred_value'],cuts=b['cut_count'],interval_discrepancy=bl>u+1e-6 or b['primal']<al-1e-6))
def summarize(a):
 d=np.array([r['reference_common_gap']-r['candidate_gap']for r in a])
 return dict(n=len(a),wins=int((d>1e-10).sum()),ties=int((abs(d)<=1e-10).sum()),losses=int((d< -1e-10).sum()),candidate_gap_mean=float(np.mean([r['candidate_gap']for r in a])),reference_common_gap_mean=float(np.mean([r['reference_common_gap']for r in a])),reference_native_gap_mean=float(np.mean([r['reference_native_gap']for r in a])),strict=sum(r['candidate_strict']for r in a),ref_optimal=sum(r['reference_numerical_optimal']for r in a),original_warm_admitted=sum(r['original_warm_admitted']for r in a),transfer_admitted=sum(r['transfer_admitted']for r in a),nonadmitted_already_equal=sum(not r['transfer_admitted'] and abs(r['original_warm_value']-r['transferred_value'])<=1e-10 for r in a),interval_discrepancies=sum(r['interval_discrepancy']for r in a),candidate_total_mean=float(np.mean([r['candidate_seconds']for r in a])),reference_total_mean=float(np.mean([r['reference_seconds']for r in a])))
result={str(p):summarize([r for r in out if r['p']==p])for p in [2,3,4]};result['all']=summarize(out);result['intended']=24;result['unavailable_reference']=missing
Path('reviewer_stress_summary.json').write_text(json.dumps(result,indent=2))
with open('reviewer_stress_rows.csv','w')as f:w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
print(json.dumps(result,indent=2))
