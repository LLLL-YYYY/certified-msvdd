"""Phase04 independent frozen six-dataset holdout, ten fixed stratified splits.
Native contamination, no train labels used, train min-max, val-only selection.
Local dual prior and radius ablation from Phase03, no further method selection.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,json,time,concurrent.futures,hashlib
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from budget_weighted import fit,wb
from response_screen import auc,ap
NAMES=['6_cardio','12_fault','25_musk','36_speech','44_Wilt','35_SpamBase','27_PageBlocks']

def frozen_priors(X,D=None):
 n=len(X);D=cdist(X,X,'sqeuclidean')if D is None else D;Z=D.copy();np.fill_diagonal(Z,np.inf);k=min(n-1,max(3,min(10,int(np.sqrt(n)))));near=np.argsort(Z,axis=1,kind='stable')[:,:k];rad=np.take_along_axis(Z,near,axis=1)[:,-1];R=rankdata(rad)/n;local=[];C=min(1.,2/k)
 for i,ix in enumerate(near):
  d=D[np.ix_(ix,ix)];beta,v,rr,_=wb(d,np.full(len(ix),C));cross=D[i,ix];diff=float(cross@beta)-(d@beta);cap=np.minimum(C,beta)
  with np.errstate(divide='ignore',invalid='ignore'):step=np.minimum(cap,np.maximum(0,np.where(cross>0,diff/(2*cross),cap)))
  inc=max(0,float((step*diff-step*step*cross).max()))/C;local.append(rad[i]+inc)
 def w(r):v=1-.8*r*r;return v/v.mean()
 return {'unit':np.ones(n),'radius':w(R),'local_dual':w(rankdata(local)/n)}

def split_new(name,rep):
 r=np.load(Path('phase3_public')/(name+'.npz'),allow_pickle=False);X=r['X'].astype(float);y=r['y'].astype(int).ravel();ids=np.arange(len(X));tr,other=train_test_split(ids,train_size=.30,random_state=20261400+rep,stratify=y);v,t=train_test_split(other,train_size=2/7,random_state=20261500+rep,stratify=y[other]);lo=X[tr].min(axis=0);hi=X[tr].max(axis=0);keep=hi>lo;assert keep.any();Z=(X[:,keep]-lo[keep])*2/(hi-lo)[keep]-1;return Z[tr],Z[v],Z[t],y[v]==1,y[t]==1,dict(train=tr.tolist(),val=v.tolist(),test=t.tolist(),n_features=int(keep.sum()),train_labels_positive=int(y[tr].sum()))

def one(name,rep):
 st=time.perf_counter();X,V,T,yv,yt,ids=split_new(name,rep);Q=np.vstack([V,T]);D0=cdist(X,X,'sqeuclidean');Dq0=cdist(Q,X,'sqeuclidean');med=max(1e-9,np.median(D0));n=len(X);ini={p:[KMeans(n_clusters=p,n_init=1,random_state=r).fit_predict(X)for r in [0,1]]for p in [1,2,3]};sel={};records=[]
 def rec(name,param,s):
  va=auc(yv,s[:len(V)]);r=dict(method=name,param=param,val_auc=va,test_auc=auc(yt,s[len(V):]),test_ap=ap(yt,s[len(V):]));records.append(r)
  if name not in sel or va>sel[name]['val_auc']+1e-12:sel[name]=r
 for name1,w in frozen_priors(X,D0).items():
  for fac in [None,1.]:
   D=D0 if fac is None else 2*(-np.expm1(-D0/med));Dq=Dq0 if fac is None else 2*(-np.expm1(-Dq0/med))
   for p in [1,2,3]:
    for C in [.05,.1,.2]:
     model=fit(D,w*C,p,0,ini[p]);
     if model is None:continue
     ix,fs=model;R=np.array([f[2]for f in fs]);ms=np.column_stack([Dq[:,s]@f[0]-f[1]-f[2]for s,f in zip(ix,fs)]);score=(ms/np.maximum(R,max(np.median(R)*.25,1e-8))).min(axis=1);param=dict(C=C,p=p,kernel='linear'if fac is None else 'rbf');rec(name1,param,score)
     if name1=='unit':rec('unit_raw',param,ms.min(axis=1))
 for k in [3,5,10,20,30]:
  if k>=n:continue
  s=np.partition(Dq0,k-1,axis=1);rec('knn',dict(k=k),s[:,k-1]);rec('avg_knn',dict(k=k),s[:,:k].mean(axis=1));model=LocalOutlierFactor(n_neighbors=k,novelty=True).fit(X);rec('lof',dict(k=k),-model.score_samples(Q))
 for nu in [.05,.1,.2]:
  for gamma in [.25/med,1/med,4/med]:
   model=OneClassSVM(nu=nu,gamma=gamma).fit(X);rec('ocsvm',dict(nu=nu,gamma=gamma),-model.decision_function(Q))
 for mf in [.5,1.]:
  for ms in [64,128,256]:
   model=IsolationForest(n_estimators=100,max_samples=min(ms,n),max_features=mf,random_state=0,n_jobs=1).fit(X);rec('iforest',dict(max_features=mf,max_samples=ms),-model.score_samples(Q))
 return dict(dataset=name,rep=rep,n_train=n,n_val=len(V),n_test=len(T),pos_val=int(yv.sum()),pos_test=int(yt.sum()),splits=ids,selected=sel,records=records,elapsed=time.perf_counter()-st)
if __name__=='__main__':
 jobs=[(n,r)for r in range(1,11)for n in NAMES];done=set();p=Path('phase4_holdout.jsonl')
 if p.exists():
  for line in p.read_text().splitlines():
   q=json.loads(line)
   if 'selected'in q:done.add((q['dataset'],q['rep']))
 jobs=[j for j in jobs if j not in done]
 with concurrent.futures.ProcessPoolExecutor(max_workers=6)as e:
  fut={e.submit(one,*j):j for j in jobs}
  for f in concurrent.futures.as_completed(fut):
   j=fut[f]
   try:r=f.result()
   except Exception as err:r=dict(dataset=j[0],rep=j[1],error=repr(err))
   print(j,'ok'if 'selected'in r else r['error'],flush=True)
   with open(p,'a')as o:o.write(json.dumps(r)+'\n')
