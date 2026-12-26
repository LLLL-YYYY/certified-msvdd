import json,time,numpy as np
from pathlib import Path
from kernel_guarded import rbf_grids,scores
from profile_mass_kernel import ProfileMass
from sklearn.metrics import roc_auc_score
for q in map(json.loads,open('kernel_pilot.jsonl')):
 f=Path(q['origin']);X=np.load(f).T;t=next(f.parent.glob('data_test_*_0.05_1.npy'));T=np.load(t).T;y=np.load(str(t).replace('data_test','clust_test'))==-1;st=time.perf_counter();g=rbf_grids(X,q['sigma']);gt=time.perf_counter()-st;r=ProfileMass(X,q['C'],q['p'],q['sigma'],limit=8,grids=g,weighted=True).run();r.update(dataset=q['dataset'],n=len(X),p=q['p'],C=q['C'],origin=str(f),grid_elapsed=gt,total_elapsed=r['elapsed']+gt,auc=float(roc_auc_score(y,scores(X,T,r))));print(r['dataset'],r['status'],r['gap'],r['auc'],r['total_elapsed'],flush=True)
 with open('profile_weighted_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
