"""Exploratory training-only cross-fitted dual residual contrast metric.
Pseudo-outliers from out-of-fold multi-ball geometry, not labels. Preserve each
feature scale in a bounded SPD geometry. Compare whitened and non-crossfit controls.
Not a globally optimized new metric objective and not a claim of novelty by itself.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,time,json,concurrent.futures
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
import response_screen as rs

def initial(X,p):return [KMeans(n_clusters=p,n_init=1,random_state=r).fit_predict(X)for r in [0,1]]
def residuals(train,query):
 D=cdist(train,train,'sqeuclidean');m,_=rs.fit_model(train,D,.1,2,0,initial(train,2));ix,fs=m;cent=np.array([f[1]@train[s]for s,f in zip(ix,fs)]);R=np.array([f[3]for f in fs]);margin=cdist(query,cent,'sqeuclidean')-R;j=margin.argmin(axis=1);return query-cent[j],margin[np.arange(len(query)),j]
def normalized(M):
 M=(M+M.T)/2;M*=len(M)/max(np.trace(M),1e-12);return M
def inverse_sqrt(S):
 l,U=np.linalg.eigh((S+S.T)/2);return (U/np.sqrt(np.maximum(l,1e-12)))@U.T
def metric_from_residual(R,z,contrast=True):
 n,d=R.shape;idx=np.argsort(z,kind='stable');k=max(1,int(np.ceil(.2*n)));high=R[idx[-k:]];low=R[idx[:-k]];A=low.T@low/max(1,len(low));B=high.T@high/max(1,len(high));tau=max(np.trace(A)/d,1e-8);A=.8*A+.2*tau*np.eye(d);W=inverse_sqrt(A)
 if contrast:
  L,U=np.linalg.eigh(W@B@W);L=np.clip(L,.5,4.);Z=(U*np.sqrt(L))@U.T;M=normalized(W@Z@W)
 else:M=normalized(W@W)
 # bound feature eigenvalues and preserve all directions; normalized mixed metric.
 L,U=np.linalg.eigh(M);M=normalized((U*np.clip(L,.1,10.))@U.T);return .5*np.eye(d)+.5*M

def transforms(X):
 n,d=X.shape;R=np.zeros_like(X);z=np.zeros(n)
 for train,test in KFold(n_splits=3,shuffle=True,random_state=20261225).split(X):R[test],z[test]=residuals(X[train],X[test])
 I,zi=residuals(X,X);center=X-X.mean(axis=0);A=center.T@center/max(1,n);tau=max(np.trace(A)/d,1e-8);G=normalized(np.linalg.inv(.8*A+.2*tau*np.eye(d)));G=.5*np.eye(d)+.5*G
 return {'identity':np.eye(d),'global_white':G,'within_white':metric_from_residual(R,z,False),'infit_contrast':metric_from_residual(I,zi,True),'crossfit_contrast':metric_from_residual(R,z,True)}

def evaluate(X,V,T,yv,yt):
 Q=np.vstack([V,T]);records=[];sel={}
 def reg(method,param,score):
  va=rs.auc(yv,score[:len(V)]);r=dict(method=method,param=param,val_auc=va,test_auc=rs.auc(yt,score[len(V):]),test_ap=rs.ap(yt,score[len(V):]));records.append(r)
  if method not in sel or va>sel[method]['val_auc']+1e-12:sel[method]=r
 for kind,M in transforms(X).items():
  l,U=np.linalg.eigh(M);A=U*np.sqrt(np.maximum(l,1e-12));x=X@A;q=Q@A;D0=cdist(x,x,'sqeuclidean');Dq0=cdist(q,x,'sqeuclidean');median=max(np.median(D0),1e-8);n=len(X);initials={p:initial(x,p)for p in [1,2,3]}
  for k in [3,5,10,20,30]:
   if k<n:reg(kind+'_knn',{'k':k},np.partition(Dq0,k-1,axis=1)[:,k-1])
  for fac in [None,1.]:
   D=D0 if fac is None else 2*(-np.expm1(-D0/median));Dq=Dq0 if fac is None else 2*(-np.expm1(-Dq0/median))
   for p in [1,2,3]:
    for C in [.05,.1,.2]:
     km=0 if fac is None else int(np.ceil(1/C-1e-12))
     if p*km>n:continue
     m,o=rs.fit_model(x,D,C,p,km,initials[p]);
     if m is None:continue
     s=rs.score_all(D,Dq,m,C);param=dict(kernel='linear'if fac is None else 'rbf',p=p,C=C)
     for method in ['raw','response_scaled']:reg(kind+'_'+method,param,s[method])
 return sel,records

def one(name,c,rep):
 X,V,T,yv,yt=rs.split(name,c,rep);s,r=evaluate(X,V,T,yv,yt);return dict(dataset=name,contamination=c,rep=rep,selected=s,records=r)
if __name__=='__main__':
 names=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment'];jobs=[(name,c,r)for r in range(1,6)for c in [.05,.1,.15,.2]for name in names]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4)as e:
  fs={e.submit(one,*j):j for j in jobs}
  for f in concurrent.futures.as_completed(fs):
   j=fs[f]
   try:r=f.result()
   except Exception as err:r=dict(dataset=j[0],contamination=j[1],rep=j[2],error=repr(err))
   print(j,'ok'if 'selected'in r else r['error'],flush=True)
   with open('crossfit_metric_screen.jsonl','a')as o:o.write(json.dumps(r)+'\n')
