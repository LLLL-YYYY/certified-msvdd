"""Training-only crossfit cap redistribution with normalized budget.
Use radius reliability (strong ablation), local dual insertion response, and
out-of-fold weighted multi-ball residual. Frozen small alternatives; no claim of
novelty/independent test on previously viewed source panel."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, time,json,concurrent.futures
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from budget_weighted import prior_weights,fit,wb
from response_screen import split,auc,ap

def ranks(X):
 n=len(X);D=cdist(X,X,'sqeuclidean');Z=D.copy();np.fill_diagonal(Z,np.inf);k=min(n-1,max(3,min(10,int(np.sqrt(n)))));near=np.argsort(Z,axis=1,kind='stable')[:,:k];rad=np.take_along_axis(Z,near,axis=1)[:,-1];R=rankdata(rad)/n
 # Point excluded from its own local training set; local dual mass-transfer insertion
 # response is computed from feasible weights in the neighborhood with capped mass.
 local=[];C=min(1.,2/k)
 for i,ix in enumerate(near):
  d=D[np.ix_(ix,ix)];beta,v,rr,_=wb(d,np.full(len(ix),C));mass=1.;cross=D[i,ix];diff=float(cross@beta)-(d@beta);cap=np.minimum(C,beta)
  with np.errstate(divide='ignore',invalid='ignore'):step=np.minimum(cap,np.maximum(0,np.where(cross>0,diff/(2*cross),cap)))
  inc=max(0,float((step*diff-step*step*cross).max()))/C;local.append(rad[i]+inc)
 LD=rankdata(local)/n;oo=np.zeros(n);weights=prior_weights(X)['radius_weight']
 for tr,te in KFold(n_splits=3,shuffle=True,random_state=20261225).split(X):
  D0=D[np.ix_(tr,tr)];cap=.1*weights[tr]/weights[tr].mean();ini=[KMeans(n_clusters=2,n_init=1,random_state=q).fit_predict(X[tr])for q in [0,1]];m=fit(D0,cap,2,0,ini);ix,fs=m;rr=np.array([f[2]for f in fs]);ms=np.column_stack([D[np.ix_(te,tr[s])]@f[0]-f[1]-f[2]for s,f in zip(ix,fs)]);oo[te]=(ms/np.maximum(rr,max(np.median(rr)*.25,1e-8))).min(axis=1)
 O=rankdata(oo)/n
 def weights_from(r):w=1-.8*r*r;return w/w.mean()
 return {'radius':weights_from(R),'local_dual':weights_from(LD),'crossfit_blend':weights_from(.7*R+.3*O),'dual_crossfit':weights_from(.5*LD+.5*O)}

def evaluate(X,V,T,yv,yt):
 n=len(X);Q=np.vstack([V,T]);D0=cdist(X,X,'sqeuclidean');Dq0=cdist(Q,X,'sqeuclidean');med=max(1e-9,np.median(D0));ini={p:[KMeans(n_clusters=p,n_init=1,random_state=r).fit_predict(X)for r in [0,1]]for p in [1,2,3]};sel={};records=[]
 for name,w in ranks(X).items():
  for fac in [None,1.]:
   D=D0 if fac is None else 2*(-np.expm1(-D0/med));Dq=Dq0 if fac is None else 2*(-np.expm1(-Dq0/med))
   for p in [1,2,3]:
    for C in [.05,.1,.2]:
     model=fit(D,w*C,p,0,ini[p]);
     if model is None:continue
     ix,fs=model;R=np.array([f[2]for f in fs]);ms=np.column_stack([Dq[:,s]@f[0]-f[1]-f[2]for s,f in zip(ix,fs)]);score=(ms/np.maximum(R,max(np.median(R)*.25,1e-8))).min(axis=1);va=auc(yv,score[:len(V)]);r=dict(method=name,C=C,p=p,kernel='linear'if fac is None else 'rbf',val_auc=va,test_auc=auc(yt,score[len(V):]),test_ap=ap(yt,score[len(V):]));records.append(r)
     if name not in sel or va>sel[name]['val_auc']+1e-12:sel[name]=r
 return sel,records

def one(name,c,rep):
 X,V,T,yv,yt=split(name,c,rep);s,r=evaluate(X,V,T,yv,yt);return dict(dataset=name,contamination=c,rep=rep,selected=s,records=r)
if __name__=='__main__':
 names=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment'];jobs=[(name,c,r)for r in range(1,6)for c in [.05,.1,.15,.2]for name in names]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4)as e:
  fs={e.submit(one,*j):j for j in jobs}
  for f in concurrent.futures.as_completed(fs):
   j=fs[f]
   try:r=f.result()
   except Exception as err:r=dict(dataset=j[0],contamination=j[1],rep=j[2],error=repr(err))
   print(j,'ok'if 'selected'in r else r['error'],flush=True)
   with open('dual_budget_screen.jsonl','a')as o:o.write(json.dumps(r)+'\n')
