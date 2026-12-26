from pathlib import Path
import numpy as np,json,time,sys
from bnb import Solver
from pilot import solve
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import cdist
from types import SimpleNamespace
sys.path.insert(0,'author_source')
from utilities import predict_scores
names=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
for name in names:
 d=Path('author_source/RDB/Data_'+name);file=next(d.glob('data_train_*_0.05_1.npy'));x=np.load(file).T
 val=next(d.glob('data_val_*_0.05_1.npy'));test=next(d.glob('data_test_*_0.05_1.npy'));v=np.load(val).T;t=np.load(test).T; yv=np.load(str(val).replace('data_val','clust_val'))==-1;yt=np.load(str(test).replace('data_test','clust_test'))==-1
 for p in [2]:
  C=.1
  for mode in ['base','branch_witness']:
   if mode=='base':r=solve(x,C,p,'base',limit=12)
   else:r=Solver(x,C,p,limit=12,lookahead=True).run()
   r.update(dataset=name,C=C,p=p,n=len(x),origin=str(file),rep=1,contamination=.05)
   if 'centers' in r:
    c=np.array(r['centers']);R=np.array(r['radii']);
    # Evaluate only after optimization; mirrored author score on concatenated matrices plus independent per-query score.
    allx=np.vstack((x,v,t));obj=SimpleNamespace(x=x,alpha=None,R=R,c=c,p=len(c),kernel='linear',sigma=None,degree=None);scores,*_=predict_scores(obj,allx); clean=(cdist(allx,c,'sqeuclidean')-R).min(axis=1)
    r['author_auc']=float(roc_auc_score(yt,scores[-len(t):]));r['auc']=float(roc_auc_score(yt,clean[-len(t):]));r['val_auc']=float(roc_auc_score(yv,clean[len(x):len(x)+len(v)]))
   with open('full_pilot.jsonl','a') as f:f.write(json.dumps(r)+'\n')
   print(name,len(x),mode,r.get('status'),r.get('primal'),r.get('dual'),r.get('elapsed'),r.get('auc'),flush=True)
