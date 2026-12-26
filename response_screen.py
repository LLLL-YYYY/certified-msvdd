"""Validation-only screen on all 160 official splits; heuristic fits (not certificates).
New fixed-partition response: feasible one-donor mass transfer; signed inside margin.
All candidate fitting on training data only, no test-based selection. Score variants are
frozen before held-out rep2–5 results; read result rows only after complete runs.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,time,json,glob,sys
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from pathlib import Path

def fit_ball(D,C):
 s=len(D);m=min(1.,s*C);a=np.full(s,m/s);g=D@a/m
 if m<s*C-1e-12:
  for _ in range(160):
   i=int(np.argmax(np.where(a<C-1e-12,g,-np.inf)));j=int(np.argmin(np.where(a>1e-12,g,np.inf)));df=g[i]-g[j]
   if df<1e-8 or i==j:break
   den=2*D[i,j]/m;delta=min(C-a[i],a[j],df/den if den>0 else np.inf)
   if delta<1e-14:break
   a[i]+=delta;a[j]-=delta;g+=delta*(D[:,i]-D[:,j])/m
 beta=a/a.sum();v=beta@D@beta/2;dst=np.maximum(0,D@beta-v);R=np.r_[0.,np.sort(dst)];obj=R+C*np.maximum(0,dst[None,:]-R[:,None]).sum(axis=1);k=int(obj.argmin());return a,beta,float(v),float(R[k]),float(obj[k])

def fit_model(X,D,C,p,kmin,initials):
 n=len(X);cache={};best=None;best_obj=np.inf
 for ini in initials:
  l=ini.copy()
  if kmin:
   cost=np.ones((n,p));cost[np.arange(n),l]=0.;l=constrained_assign(cost,kmin)
  for _ in range(16):
   ix=[np.flatnonzero(l==j)for j in range(p)];ix=[u for u in ix if len(u)]
   if kmin and len(ix)!=p:break
   fs=[]
   for s in ix:
    key=tuple(s)
    if key not in cache:cache[key]=fit_ball(D[np.ix_(s,s)],C)
    fs.append(cache[key])
   R=np.array([f[3]for f in fs]);sz=np.array([len(s)for s in ix]);ms=np.column_stack([D[:,s]@f[1]-f[2]-f[3]for s,f in zip(ix,fs)]);cost=np.maximum(0,ms);new=constrained_assign(cost,kmin)
   # For kernel model support coefficients remain with the assigned group, so evaluate
   # current assignment exactly for heuristic objective, not the proposed reassignment.
   obj=float(sum(f[4]for f in fs));
   if obj<best_obj:best_obj=obj;best=(ix,fs)
   if len(ix)!=p or all(np.array_equal(np.flatnonzero(new==j),s)for j,s in enumerate(ix)):break
   l=new
 return best,best_obj

def constrained_assign(cost,k):
 n,p=cost.shape;lab=cost.argmin(axis=1)
 if k:
  slots=np.repeat(np.arange(p),k);rows,cols=linear_sum_assignment((cost-cost[np.arange(n),lab,None])[:,slots]);lab[rows]=slots[cols]
 return lab

def score_all(D,Dq,model,C):
 ix,fs=model;raw=[];response=[];blend=[];scaled=[]
 med=max(np.median([f[3]for f in fs]),np.median(D)*.05,1e-8)
 for s,f in zip(ix,fs):
  a,b,v,R,_=f;Ds=D[np.ix_(s,s)];cross=Dq[:,s];dist=cross@b-v;margin=dist-R;raw.append(margin);m=a.sum()
  # one-donor transfer at fixed existing dual mass. For any donor alpha_i>0,
  # beta<=min(C,alpha_i), improvement beta*(g_q-g_i)-beta²*D_qi/m.
  # If adding a point changes allowed mass (small group), also consider scaling all
  # prior weights (new mass min(1,(s+1)C)), a feasible candidate.
  diff=(cross@a/m)[:,None]-(Ds@a/m)[None,:];cap=np.minimum(C,a)[None,:];
  with np.errstate(divide='ignore',invalid='ignore'):
   step=np.minimum(cap,np.maximum(0,np.where(cross>0,diff*m/(2*cross),cap)))
  inc=np.maximum(0,(step*diff-step*step*cross/m).max(axis=1));
  m2=min(1.,(len(s)+1)*C);betalo=max(0,m2-m);betahi=min(C,m2);old=m*v;crossw=cross@a;A=(old/m-crossw/m)/m2;B=(-2*old+crossw)/m
  with np.errstate(divide='ignore',invalid='ignore'):
   vert=np.clip(np.where(A<0,-B/(2*A),betalo),betalo,betahi)
  def value(t):q=(m2-t)/m;return (q*q*m*old+q*t*crossw)/m2-old
  inc=np.maximum(inc,np.maximum(np.maximum(value(betalo),value(betahi)),value(vert)));inc=np.maximum(0,inc)
  signed=np.minimum(0,margin)+inc/C;response.append(signed);blend.append(.5*margin+.5*signed);scaled.append((.5*margin+.5*signed)/max(R,med*.25))
 return dict(raw=np.min(raw,axis=0),response=np.min(response,axis=0),response_blend=np.min(blend,axis=0),response_scaled=np.min(scaled,axis=0))

def auc(y,s):return float(roc_auc_score(y,s))
def ap(y,s):return float(average_precision_score(y,s))

def split(name,cont,rep):
 d=Path('author_source/RDB/Data_'+name);read=lambda part,prefix='data':np.load(next(d.glob(f'{prefix}_{part}_*_{cont}_{rep}.npy')))
 X=read('train').T;V=read('val').T;T=read('test').T;yv=read('val','clust')==-1;yt=read('test','clust')==-1;return X,V,T,yv,yt

def one(name,cont,rep):
 X,V,T,yv,yt=split(name,cont,rep);Q=np.vstack([V,T]);D0=cdist(X,X,'sqeuclidean');Dq0=cdist(Q,X,'sqeuclidean');median=max(np.median(D0),1e-8);n=len(X);records=[];choices={}
 def record(method,param,s):
  val=auc(yv,s[:len(V)]);item=dict(method=method,param=param,val_auc=val,test_auc=auc(yt,s[len(V):]),test_ap=ap(yt,s[len(V):]));records.append(item)
  # deterministic predeclared tie rule: first candidate in fixed grid order.
  if method not in choices or val>choices[method]['val_auc']+1e-12:choices[method]=item
 initials={p:[KMeans(n_clusters=p,n_init=1,random_state=r).fit_predict(X)for r in [0,1]] for p in [1,2,3]}
 # Same model/parameter grid for all four score modes; no test selection.
 for fac in [None,1.,.25,4.]:
  D=D0 if fac is None else 2*(-np.expm1(-D0/(median*fac)));Dq=Dq0 if fac is None else 2*(-np.expm1(-Dq0/(median*fac)))
  for p in [1,2,3]:
   for C in [.05,.1,.2]:
    km=0 if fac is None else int(np.ceil(1/C-1e-12))
    if p*km>n:continue
    model,obj=fit_model(X,D,C,p,km,initials[p]);
    if model is None:continue
    param=dict(kernel='linear'if fac is None else 'rbf',sigma_factor=fac,p=p,C=C,obj=obj)
    for method,s in score_all(D,Dq,model,C).items():record(method,param,s)
 # Strong, independently tuned simple baselines: same validation labels as candidate.
 for nu in [.05,.1,.2]:
  for gamma in [.25/median,1/median,4/median]:
   model=OneClassSVM(nu=nu,gamma=gamma).fit(X);record('ocsvm',{'nu':nu,'gamma':gamma},-model.decision_function(Q))
 for k in [3,5,10,20,30]:
  if k>=n:continue
  sort=np.sort(Dq0,axis=1);record('knn',{'k':k},sort[:,k-1]);record('avg_knn',{'k':k},sort[:,:k].mean(axis=1))
  lof=LocalOutlierFactor(n_neighbors=k,novelty=True).fit(X);record('lof',{'k':k},-lof.score_samples(Q))
 # Selection among frozen response variants by validation only, preserve raw model as matched separate candidate.
 resp=max([choices[k]for k in ['response','response_blend','response_scaled']],key=lambda r:r['val_auc']);choices['response_selected']=resp
 # New-model vs raw may tie or lose. No combining other families post hoc.
 return dict(dataset=name,contamination=cont,rep=rep,n=n,selected=choices,records=records)
if __name__=='__main__':
 import concurrent.futures
 names=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment'];jobs=[(name,c,r)for r in [1,2,3,4,5]for c in [.05,.1,.15,.2]for name in names]
 # rep1,.05 development already seen; keep distinct from 152 remaining rows.
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
  futs={ex.submit(one,*job):job for job in jobs}
  for f in concurrent.futures.as_completed(futs):
   job=futs[f]
   try:r=f.result()
   except Exception as e:r=dict(dataset=job[0],contamination=job[1],rep=job[2],error=repr(e))
   with open('response_screen.jsonl','a')as o:o.write(json.dumps(r)+'\n')
   print(job,'ok'if 'selected'in r else r['error'],flush=True)
