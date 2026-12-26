"""All 80 fixed splits; source-clustered paired inference and Holm correction."""
import json,itertools,hashlib
from pathlib import Path
import numpy as np
NAMES=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
rows={}
for x in map(json.loads,Path('reviewer_prediction_panel.jsonl').read_text().splitlines()):
 if 'selected' not in x:continue
 k=(x['dataset'],x['level'],x['rep']);assert k not in rows;rows[k]=x
assert set(rows)==set(itertools.product(NAMES,[.05,.1],range(1,6))),'Incomplete fixed prediction panel'
for x in rows.values():
 for k,f in x['origins'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==x['hashes'][k]
 for k in ['val','test']:assert hashlib.sha256(Path(x['origins'][k].replace('data_','clust_')).read_bytes()).hexdigest()==x['hashes'][k+'_labels']
 for m in ['warm_msvdd','refined_msvdd','knn','avg_knn','lof','ocsvm','iforest']:
  candidates=[r for r in x['records']if r['method']==m]
  opt=max(candidates,key=lambda r:(r['val_auc'],r['val_ap']))
  assert x['selected'][m]==opt
 choice=max([x['selected']['warm_msvdd'],x['selected']['refined_msvdd']],key=lambda r:(r['val_auc'],r['val_ap']))
 assert x['selected']['validation_choice']['selected_stage']==choice['method']
res={}
for key in next(iter(rows.values()))['selected']:
 a=[x['selected'][key]for x in rows.values()]
 res[key]={m:float(np.mean([v[m]for v in a]))for m in ['val_auc','val_ap','test_auc','test_ap']}
res['validation_choice']['refined_selected']=sum(x['selected']['validation_choice']['selected_stage']=='refined_msvdd'for x in rows.values())
rng=np.random.default_rng(20261226);comparisons=[]
for ref in ['warm_msvdd','refined_msvdd','knn','avg_knn','lof','ocsvm','iforest']:
 for metric in ['test_auc','test_ap']:
  d={n:np.mean([x['selected']['validation_choice'][metric]-x['selected'][ref][metric]for x in rows.values()if x['dataset']==n])for n in NAMES}
  a=np.array(list(d.values()));obs=abs(a.mean());p=sum(abs(np.dot(a,s)/len(a))>=obs-1e-12 for s in itertools.product([-1,1],repeat=len(a)))/(2**len(a))
  ci=np.quantile(a[rng.integers(0,len(a),size=(10000,len(a)))].mean(1),[.025,.975])
  comparisons.append(dict(reference=ref,metric=metric,dataset_mean_diff=float(a.mean()),dataset_bootstrap_ci=list(map(float,ci)),sign_flip_p=p,wins=int((a>1e-12).sum()),ties=int((abs(a)<=1e-12).sum()),losses=int((a< -1e-12).sum()),source_differences={n:float(x)for n,x in d.items()}))
prev=0.
for i,j in enumerate(sorted(range(len(comparisons)),key=lambda j:comparisons[j]['sign_flip_p'])):
 prev=max(prev,min(1.,(len(comparisons)-i)*comparisons[j]['sign_flip_p']));comparisons[j]['holm_p']=prev
out=dict(n_splits=len(rows),n_sources=len(NAMES),metrics=res,comparison=comparisons,refined_gap_mean=float(np.mean([x['selected']['refined_msvdd']['training_gap']for x in rows.values()])),refined_strict=sum(x['selected']['refined_msvdd']['training_gap']<=1e-6 for x in rows.values()),refined_lower_training_upper=sum(x['selected']['refined_msvdd']['training_upper']<x['selected']['warm_msvdd']['training_upper']-1e-9 for x in rows.values()))
Path('reviewer_prediction_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
