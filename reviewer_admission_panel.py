"""Fresh contamination conditions (15%,20%), same eight official sources,
five repeats each. Predeclared conditional-admission score derived from the
unchanged soft-ball objective. Evaluate raw and marginal scores on common
warm descriptors, not a claim that margin score itself is certified.
Validation-only selection across six original fixed hyperparameter choices.
References kNN, avg-kNN, LOF, OCSVM, IF use the same validation rule.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,time,concurrent.futures
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from kernel_guarded import KernelGuarded,rbf_grids,scores
from guarded import G
from reviewer_prediction_panel import load,NAMES,CS,SCALES

def admission(X,Q,B,R,masks,C,sig,grid):
 D0=2*(-np.expm1(-cdist(X,X,'sqeuclidean')/sig));DQ=2*(-np.expm1(-cdist(Q,X,'sqeuclidean')/sig))
 V=.5*np.einsum('ij,jk,ik->i',B,D0,B)
 S=DQ@B.T
 # Feasible group upper (outward grid formula, numerical conversion only).
 lo,hi=grid
 U=[]
 for j,mask in enumerate(masks):
  ids=np.array([i for i in range(len(X))if int(mask)>>i&1])
  base=.5*B[j]@(lo.astype(float)/G)@B[j]
  delta=(hi[ids].astype(float)/G)@B[j]-base
  U.append(float(R[j]+C*np.maximum(0,delta-R[j]).sum()))
 # New witness (1-b)*beta on old points and b on query. Its variance:
 # (1-b)^2 V + b(1-b) S. Choose analytically feasible b in [0,C].
 denom=S-V
 b=np.divide(S-2*V,2*denom,out=np.zeros_like(S),where=denom>1e-14)
 b=np.clip(b,0,C)
 new=(1-b)**2*V+b*(1-b)*S
 return np.maximum(0,new-np.array(U)).min(axis=1)

def one(name,lev,rep):
 st=time.perf_counter();X,V,T,yv,yt,fs,hashes=load(name,lev,rep);Q=np.vstack([V,T]);n=len(X)
 D=cdist(X,X,'sqeuclidean');scale=max(float(np.median(D)),1e-12);DQ=cdist(Q,X,'sqeuclidean');selected={};records=[]
 def rec(method,param,s):
  assert np.isfinite(s).all()
  r=dict(method=method,param=param,val_auc=float(roc_auc_score(yv,s[:len(V)])),val_ap=float(average_precision_score(yv,s[:len(V)])),test_auc=float(roc_auc_score(yt,s[len(V):])),test_ap=float(average_precision_score(yt,s[len(V):])))
  records.append(r)
  if method not in selected or (r['val_auc'],r['val_ap'])>(selected[method]['val_auc'],selected[method]['val_ap']):selected[method]=r
 for C in CS:
  for f in SCALES:
   sig=scale*f;grid=rbf_grids(X,sig);g=KernelGuarded(X,C,2,sig,grids=grid);g.warm();B,R,masks=g.best;param=dict(C=C,p=2,sigma=sig,scale=f)
   raw=scores(X,Q,dict(centers=B,radii=R,sigma=sig))
   a=admission(X,Q,B,R,masks,C,sig,grid)
   rec('raw_msvdd',param,raw);rec('marginal_admission',param,a)
   # Admission is nonnegative, so use raw boundary margin as tie-break
   # only when the admission lower-bound proxy gives identical scores.
   rank=np.empty(len(a))
   for sl in [slice(0,len(V)),slice(len(V),len(a))]:
    order=np.lexsort((raw[sl],a[sl]));local=np.empty(len(order));local[order]=np.arange(len(order));rank[sl]=local
   rec('admission_lex',param,rank)
 best=max([selected['raw_msvdd'],selected['marginal_admission'],selected['admission_lex']],key=lambda x:(x['val_auc'],x['val_ap']))
 selected['validation_choice']={**best,'method':'validation_choice','selected_score':best['method']}
 for k in [3,5,10,20,30]:
  if k>=n:continue
  ds=np.partition(DQ,k-1,axis=1)
  rec('knn',dict(k=k),ds[:,k-1]);rec('avg_knn',dict(k=k),ds[:,:k].mean(axis=1))
  rec('lof',dict(k=k),-LocalOutlierFactor(n_neighbors=k,novelty=True).fit(X).score_samples(Q))
 for nu in [.05,.1,.2]:
  for gamma in [.25/scale,1/scale,4/scale]:rec('ocsvm',dict(nu=nu,gamma=gamma),-OneClassSVM(nu=nu,gamma=gamma).fit(X).decision_function(Q))
 for mf in [.5,1.]:
  for size in [64,128,256]:rec('iforest',dict(max_features=mf,max_samples=size),-IsolationForest(n_estimators=100,max_samples=min(size,n),max_features=mf,random_state=0,n_jobs=1).fit(X).score_samples(Q))
 return dict(dataset=name,level=lev,rep=rep,n_train=n,n_val=len(V),n_test=len(T),hashes=hashes,origins={k:str(v)for k,v in fs.items()},selected=selected,records=records,elapsed=time.perf_counter()-st)
if __name__=='__main__':
 path=Path('reviewer_admission_panel.jsonl');done={(r['dataset'],r['level'],r['rep'])for r in map(json.loads,path.read_text().splitlines())if 'selected'in r}if path.exists()else set()
 jobs=[(n,l,r)for l in [.15,.2]for r in range(1,6)for n in NAMES if (n,l,r)not in done]
 with concurrent.futures.ProcessPoolExecutor(max_workers=3)as e:
  f={e.submit(one,*j):j for j in jobs}
  for q in concurrent.futures.as_completed(f):
   j=f[q]
   try:r=q.result()
   except Exception as ex:r=dict(dataset=j[0],level=j[1],rep=j[2],error=repr(ex))
   with path.open('a')as o:o.write(json.dumps(r)+'\n')
   print(j,'OK'if 'selected'in r else r.get('error'),flush=True)
