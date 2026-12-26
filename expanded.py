from guarded import Guarded
from bnb import Solver
from pathlib import Path
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score,average_precision_score
import numpy as np,json,time
names=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
for name in ['synthetic']+names:
 d=Path('author_source/Data') if name=='synthetic' else Path('author_source/RDB/Data_'+name)
 for contam in ([.05,.1,.15,.2] if name=='synthetic' else [.05]):
  f=next(d.glob(f'data_train_*_{contam}_1.npy'));X=np.load(f).T;t=next(d.glob(f'data_test_*_{contam}_1.npy'));T=np.load(t).T;yt=np.load(str(t).replace('data_test','clust_test'))==-1
  for p in ([2,3] if name=='synthetic' else [3]):
   start=time.perf_counter();r=Guarded(X,.1,p,limit=18).run();r.update(dataset=name,contamination=contam,p=p,C=.1,n=len(X),origin=str(f),total_elapsed=time.perf_counter()-start)
   c=np.array(r['centers']);R=np.array(r['radii']);score=(cdist(T,c,'sqeuclidean')-R).min(axis=1);r['auc']=float(roc_auc_score(yt,score));r['ap']=float(average_precision_score(yt,score))
   with open('expanded.jsonl','a') as fo:fo.write(json.dumps(r)+'\n')
   print(name,contam,p,r['status'],r['gap'],r['total_elapsed'],r['auc'],flush=True)
