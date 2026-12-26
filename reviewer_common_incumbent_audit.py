"""Recompute old A–F comparisons with a common rigorously feasible upper."""
import csv,json,numpy as np
from pathlib import Path
r=[x for x in csv.DictReader(open('panel_summary_rows.csv')) if x['method']=='ours' and x['panel']!='G']
assert len(r)==90
out=[]
for p in 'ABCDEF':
 a=[x for x in r if x['panel']==p]
 u=np.array([float(x['candidate_ub'])for x in a]);l=np.array([float(x['candidate_lb'])for x in a]);lr=np.array([float(x['reference_lb'])for x in a])
 assert np.all(u>0) and np.all(lr<=u+1e-6)
 ref=np.maximum(0,(u-np.maximum(0,lr))/u);ours=(u-np.maximum(0,l))/u
 v=np.array([float(x['reference_ub'])for x in a]);t=np.array([float(x['candidate_seconds'])for x in a]);tr=np.array([float(x['reference_seconds'])for x in a])
 out.append(dict(panel=p,n=len(a),common_gap_proposed=float(ours.mean()),common_gap_reference=float(ref.mean()),common_gap_wins=int((ours<ref-1e-10).sum()),candidate_lower_wins=int((l>lr+1e-9).sum()),candidate_upper_wins=int((u<v-1e-9).sum()),candidate_total_faster=int((t<tr).sum()),mean_total_proposed=float(t.mean()),mean_total_reference=float(tr.mean()),candidate_upper_worse=int((u>v+1e-9).sum()),upper_ratio_median=float(np.median(u/v))))
Path('reviewer_common_incumbent_audit.json').write_text(json.dumps(out,indent=2))
