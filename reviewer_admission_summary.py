"""All 80 new contamination splits, same descriptor / validation-only score selection."""
import json,itertools,hashlib
from pathlib import Path
import numpy as np
NAMES=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
rows={}
for x in map(json.loads,Path('reviewer_admission_panel.jsonl').read_text().splitlines()):
 if 'selected' not in x:continue
 k=(x['dataset'],x['level'],x['rep']);assert k not in rows;rows[k]=x
assert set(rows)==set(itertools.product(NAMES,[.15,.2],range(1,6))),'Incomplete fresh contamination panel'
for x in rows.values():
 for k,f in x['origins'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==x['hashes'][k]
 for k in ['val','test']:assert hashlib.sha256(Path(x['origins'][k].replace('data_','clust_')).read_bytes()).hexdigest()==x['hashes'][k+'_labels']
 for m in ['raw_msvdd','marginal_admission','admission_lex','knn','avg_knn','lof','ocsvm','iforest']:
  assert x['selected'][m]==max([r for r in x['records']if r['method']==m],key=lambda r:(r['val_auc'],r['val_ap']))
 opt=max([x['selected'][m]for m in ['raw_msvdd','marginal_admission','admission_lex']],key=lambda r:(r['val_auc'],r['val_ap']))
 assert opt['method']==x['selected']['validation_choice']['selected_score']
base={}
for m in next(iter(rows.values()))['selected']:
 a=[x['selected'][m]for x in rows.values()]
 base[m]={k:float(np.mean([v[k]for v in a]))for k in ['val_auc','val_ap','test_auc','test_ap']}
choice_counts={k:sum(x['selected']['validation_choice']['selected_score']==k for x in rows.values())for k in ['raw_msvdd','marginal_admission','admission_lex']}
rng=np.random.default_rng(20261226);comparisons=[]
for ref in ['raw_msvdd','marginal_admission','admission_lex','knn','avg_knn','lof','ocsvm','iforest']:
 for metric in ['test_auc','test_ap']:
  vals=np.array([np.mean([x['selected']['validation_choice'][metric]-x['selected'][ref][metric]for x in rows.values()if x['dataset']==name])for name in NAMES]);obs=abs(vals.mean());p=sum(abs(np.dot(vals,s)/len(vals))>=obs-1e-12 for s in itertools.product([-1,1],repeat=len(vals)))/(2**len(vals));ci=np.quantile(vals[rng.integers(0,8,size=(10000,8))].mean(1),[.025,.975])
  comparisons.append(dict(reference=ref,metric=metric,dataset_mean_diff=float(vals.mean()),bootstrap_ci=list(map(float,ci)),sign_flip_p=p,wins=int((vals>1e-12).sum()),ties=int((abs(vals)<=1e-12).sum()),losses=int((vals< -1e-12).sum())))
prev=0.
for i,j in enumerate(sorted(range(len(comparisons)),key=lambda j:comparisons[j]['sign_flip_p'])):
 prev=max(prev,min(1.,(len(comparisons)-i)*comparisons[j]['sign_flip_p']));comparisons[j]['holm_p']=prev
out=dict(n_splits=len(rows),n_sources=len(NAMES),metrics=base,choice_counts=choice_counts,comparison=comparisons)
Path('reviewer_admission_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
