"""Frozen validation-only application protocol on all eight original sources.
Five official repetitions at 5% and 10% contamination (80 distinct splits).
Compare warm multi-sphere fitting, optimized selected model, validation-only
choice of warm/refined, and standard strong unsupervised baselines.
No test-label selection. Fixed p=2; six C/scale values for the model.
This studies actual prediction utility; it does NOT change the training
objective or guarantee that tighter optimization improves discrimination.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,time,hashlib,math,concurrent.futures
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from kernel_guarded import KernelGuarded,rbf_grids,scores
from conditional_core_table import CoreTableSolver
NAMES=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
CS=[.1,.2];SCALES=[.5,1.,2.]
def file_hash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,lev,rep):
 d=Path('author_source/RDB/Data_'+name)
 fs={kind:next(d.glob(f'data_{kind}_*_{lev}_{rep}.npy'))for kind in ['train','val','test']}
 xs={kind:np.load(f).T for kind,f in fs.items()}
 ys={kind:np.load(str(fs[kind]).replace('data_','clust_')).ravel()==-1 for kind in ['val','test']}
 assert all(len(ys[k])==len(xs[k]) and len(np.unique(ys[k]))==2 for k in ys)
 hashes={kind:file_hash(f)for kind,f in fs.items()};hashes.update({kind+'_labels':file_hash(Path(str(fs[kind]).replace('data_','clust_')))for kind in ys})
 return xs['train'],xs['val'],xs['test'],ys['val'],ys['test'],fs,hashes
def one(name,lev,rep):
 start=time.perf_counter();X,V,T,yv,yt,fs,hashes=load(name,lev,rep);Q=np.vstack([V,T]);n=len(X)
 D=cdist(X,X,'sqeuclidean');scale=max(float(np.median(D)),1e-12);DQ=cdist(Q,X,'sqeuclidean')
 candidates={};selected={};records=[]
 def record(method,param,s,meta=None):
  s=np.asarray(s).ravel();assert np.isfinite(s).all()
  r=dict(method=method,param=param,val_auc=float(roc_auc_score(yv,s[:len(V)])),val_ap=float(average_precision_score(yv,s[:len(V)])),test_auc=float(roc_auc_score(yt,s[len(V):])),test_ap=float(average_precision_score(yt,s[len(V):])))
  if meta:r.update(meta)
  records.append(r)
  old=selected.get(method)
  # Only validation AUROC, AP as deterministic tie breaker. Test never used in selection.
  if old is None or (r['val_auc'],r['val_ap'])>(old['val_auc'],old['val_ap']):selected[method]=r
  return r
 for C in CS:
  for f in SCALES:
   sig=scale*f;grid=rbf_grids(X,sig);g=KernelGuarded(X,C,2,sig,grids=grid);g.warm()
   B,Rr,masks=g.best;param=dict(C=C,p=2,kernel='rbf',sigma=sig,scale=f)
   m=dict(centers=B,radii=Rr,sigma=sig)
   r=record('warm_msvdd',param,scores(X,Q,m),dict(training_upper=g.ub))
   candidates[(C,f)]=(r,grid)
 # Optimize validation-selected hyperparameters, four search seconds; no prior search state.
 q=selected['warm_msvdd'];C=q['param']['C'];f=q['param']['scale'];sig=q['param']['sigma'];grid=candidates[(C,f)][1]
 rr=CoreTableSolver(X,C,2,sig,grids=grid,limit=4).run()
 ref=record('refined_msvdd',q['param'],scores(X,Q,rr),dict(training_upper=rr['primal'],training_lower=rr['dual'],training_gap=(rr['primal']-max(0,rr['dual']))/max(rr['primal'],1e-12),status=rr['status']))
 # Validation model selection between optimization states. This is a predictive
 # operating-point procedure, not a claim that the refined optimum dominates.
 best=max([q,ref],key=lambda r:(r['val_auc'],r['val_ap']))
 selected['validation_choice']={**best,'method':'validation_choice','selected_stage':best['method']}
 for K in [3,5,10,20,30]:
  if K>=n:continue
  ds=np.partition(DQ,K-1,axis=1)
  record('knn',dict(k=K),ds[:,K-1]);record('avg_knn',dict(k=K),ds[:,:K].mean(axis=1))
  record('lof',dict(k=K),-LocalOutlierFactor(n_neighbors=K,novelty=True).fit(X).score_samples(Q))
 for nu in [.05,.1,.2]:
  for gamma in [.25/scale,1/scale,4/scale]:
   model=OneClassSVM(nu=nu,gamma=gamma).fit(X);record('ocsvm',dict(nu=nu,gamma=gamma),-model.decision_function(Q))
 for max_features in [.5,1.]:
  for size in [64,128,256]:
   model=IsolationForest(n_estimators=100,max_samples=min(size,n),max_features=max_features,random_state=0,n_jobs=1).fit(X);record('iforest',dict(max_features=max_features,max_samples=size),-model.score_samples(Q))
 return dict(dataset=name,level=lev,rep=rep,n_train=n,n_val=len(V),n_test=len(T),val_positive=int(yv.sum()),test_positive=int(yt.sum()),hashes=hashes,origins={k:str(v)for k,v in fs.items()},selected=selected,records=records,elapsed=time.perf_counter()-start)
if __name__=='__main__':
 path=Path('reviewer_prediction_panel.jsonl');done={(r['dataset'],r['level'],r['rep'])for r in map(json.loads,path.read_text().splitlines())if 'selected'in r}if path.exists()else set()
 jobs=[(n,l,r)for l in [.05,.1]for r in range(1,6)for n in NAMES if (n,l,r)not in done]
 # Independent processes; predictive performance, not timing benchmark.
 with concurrent.futures.ProcessPoolExecutor(max_workers=3)as e:
  f={e.submit(one,*j):j for j in jobs}
  for q in concurrent.futures.as_completed(f):
   j=f[q]
   try:r=q.result()
   except Exception as ex:r=dict(dataset=j[0],level=j[1],rep=j[2],error=repr(ex))
   with path.open('a')as o:o.write(json.dumps(r)+'\n')
   print(j,'OK'if 'selected'in r else r.get('error'),flush=True)
