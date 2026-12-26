"""Strict pair identity and clustered descriptive/inference analysis.
Only complete configuration records are summarized and every incomplete key
is listed. Same-objective feasibility violations are separately flagged.
"""
import json,math,csv,itertools,statistics
from pathlib import Path
from collections import defaultdict
import numpy as np
def key(r):return (r['panel'],r['dataset'],r['rep'],r['level'],r['C'],r['p'])
def gap(r):return (r['primal']-max(0,r['dual']))/max(r['primal'],1e-15)
def stat(rows,alt='ours'):
 a=[r[alt]for r in rows];b=[r['scip']for r in rows];d=np.array([gap(y)-gap(x)for x,y in zip(a,b)]);clusters=defaultdict(list)
 for x,v in zip(a,d):clusters[x['dataset']].append(v)
 means=np.array([np.mean(v)for v in clusters.values()]);rng=np.random.default_rng(20261226)
 if len(means)>=2:
  bs=means[rng.integers(0,len(means),size=(10000,len(means)))].mean(1)
  ci=[float(v)for v in np.quantile(bs,[.025,.975])]
  obs=abs(means.mean());pp=sum(abs(float(np.dot(means,sign)/len(means)))>=obs-1e-12 for sign in itertools.product([-1,1],repeat=len(means)))/2**len(means)
 else:ci=None;pp=None
 return dict(n=len(rows),dataset_clusters=len(clusters),candidate_relative_complete=sum(gap(x)<=1e-6 for x in a),reference_numerical_complete=sum(x['status']=='optimal'for x in b),reference_relative_gap_le_1e6=sum(gap(x)<=1e-6 for x in b),candidate_gap_mean=float(np.mean([gap(x)for x in a])),reference_gap_mean=float(np.mean([gap(x)for x in b])),candidate_gap_median=float(np.median([gap(x)for x in a])),reference_gap_median=float(np.median([gap(x)for x in b])),gap_win=int((d>1e-10).sum()),gap_tie=int((abs(d)<=1e-10).sum()),gap_loss=int((d<-1e-10).sum()),lower_win=sum(x['dual']>max(0,y['dual'])+1e-9 for x,y in zip(a,b)),candidate_total_mean=float(np.mean([x['total_elapsed']for x in a])),reference_total_mean=float(np.mean([x['total_elapsed']for x in b])),candidate_total_median=float(np.median([x['total_elapsed']for x in a])),reference_total_median=float(np.median([x['total_elapsed']for x in b])),mean_gap_reduction=float(d.mean()),dataset_mean_gap_reduction=float(means.mean()),cluster_bootstrap_95=ci,cluster_sign_flip_p=pp,cluster_means={k:float(np.mean(v))for k,v in clusters.items()},warm_admitted=sum(bool(x.get('warm_admitted'))for x in b),reference_lower_above_cert_upper=sum(y['dual']>x['primal']+1e-6 for x,y in zip(a,b)),reference_upper_below_cert_lower=sum(y['primal']<x['dual']-1e-6 for x,y in zip(a,b)))
def summarize():
 allr=defaultdict(dict)
 for fname in ['phase5_panel_results.jsonl','phase6_panel_results.jsonl']:
  if not Path(fname).exists():continue
  for s in Path(fname).read_text().splitlines():
   try:r=json.loads(s)
   except json.JSONDecodeError:continue # live last line only; full log audit catches any unresolved line
   k=key(r);m=r['comparison'];assert m not in allr[k],('duplicate',k,m)
   assert math.isfinite(r['primal']) and r['primal']>=0 and math.isfinite(r['total_elapsed']) and r['total_elapsed']>=0,(k,m)
   assert r['primal']+1e-7>=r['dual'],('invalid interval',k,m)
   allr[k][m]=r
 groups=defaultdict(list);incomplete=[];flags=[];outrows=[]
 for k,v in allr.items():
  for m,x in v.items():
   ref=next(iter(v.values()))
   for field in ['data_sha256','source_sha256','n','sigma','p','C','search_budget','origin','seed_indices','retained_features']:
    assert x.get(field)==ref.get(field),(k,m,field,x.get(field),ref.get(field))
  if not {'ours','scip'}<=set(v):incomplete.append([*k,list(v)]);continue
  groups[k[0]].append(v)
  for m in ['ours','padded','projection']:
   if m not in v:continue
   x,y=v[m],v['scip']
   if y['dual']>x['primal']+1e-6 or y['primal']<x['dual']-1e-6:flags.append(dict(key=k,method=m,candidate=[x['dual'],x['primal']],reference=[y['dual'],y['primal']]))
   outrows.append(dict(panel=k[0],dataset=k[1],rep=k[2],level=k[3],C=k[4],p=k[5],method=m,n=x['n'],candidate_status=x['status'],candidate_lb=x['dual'],candidate_ub=x['primal'],candidate_gap=gap(x),candidate_seconds=x['total_elapsed'],reference_status=y['status'],reference_lb=y['dual'],reference_ub=y['primal'],reference_gap=gap(y),reference_seconds=y['total_elapsed']))
 summary={}
 expected=dict(A=32,B=8,C=18,D=16,E=8,F=8,G=8)
 for panel,rows in sorted(groups.items()):
  summary[panel]=stat(rows);summary[panel]['expected']=expected[panel]
  for alt in ['padded','projection']:
   subset=[r for r in rows if alt in r]
   if subset:
    summary[panel][alt]=stat(subset,alt)
    d=[gap(r['ours'])-gap(r[alt]) for r in subset];summary[panel][alt]['against_primary']=dict(mean_gap_reduction=float(np.mean(d)),wins=sum(v>1e-10 for v in d),ties=sum(abs(v)<=1e-10 for v in d),losses=sum(v<-1e-10 for v in d))
 out=dict(total_rows=sum(len(v)for v in allr.values()),paired_configurations=sum(len(v)for v in groups.values()),panel=summary,incomplete=incomplete,interval_discrepancies=flags)
 Path('panel_summary.json').write_text(json.dumps(out,indent=2))
 if outrows:
  with open('panel_summary_rows.csv','w')as f:w=csv.DictWriter(f,list(outrows[0]));w.writeheader();w.writerows(outrows)
 print(json.dumps(out,indent=2))
 return out
if __name__=='__main__':summarize()
