"""Local-ball insertion response for outlier ranking. Each training anchor has a
training-neighborhood soft-ball witness. The query can enter by a one-donor mass
transfer. Compare only within the same splits; development since Phase02 screen seen.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np, time,json, concurrent.futures
from scipy.spatial.distance import cdist
from response_screen import fit_ball,split,auc,ap

def local_scores(X,Q,k):
 n=len(X);D=cdist(X,X,'sqeuclidean');Dq=cdist(Q,X,'sqeuclidean');near=np.argsort(D,axis=1,kind='stable')[:,:k];query=np.argsort(Dq,axis=1,kind='stable');K=Dq[np.arange(len(Q)),query[:,k-1]];patches=query[:,:min(3,n)];C=min(1.,2./k)
 fs=[fit_ball(D[np.ix_(s,s)],C)for s in near];R=np.array([f[3]for f in fs]);V=np.array([f[2]for f in fs]);a=np.array([f[0]for f in fs]);beta=np.array([f[1]for f in fs]);train_grad=np.array([D[np.ix_(s,s)]@aa for s,aa in zip(near,a)]);rscale=np.maximum(R,np.median(R)*.1+1e-10)
 vals=[];relative=[];margins=[];spread=[]
 for j in range(patches.shape[1]):
  anchor=patches[:,j];ids=near[anchor];cross=np.take_along_axis(Dq,ids,axis=1);aw=a[anchor];mass=aw.sum(axis=1);g=(cross*aw).sum(axis=1)/mass;df=g[:,None]-train_grad[anchor]/mass[:,None]
  with np.errstate(divide='ignore',invalid='ignore'):step=np.minimum(np.minimum(C,aw),np.maximum(0,np.where(cross>0,df*mass[:,None]/(2*cross),C)))
  inc=np.maximum(0,(step*df-step*step*cross/mass[:,None]).max(axis=1));margin=(cross*beta[anchor]).sum(axis=1)-V[anchor]-R[anchor];signed=np.minimum(0,margin)+inc/C;vals.append(inc/C);relative.append(inc/(C*rscale[anchor]));margins.append(signed);spread.append(R[anchor])
 inc=np.median(vals,axis=0);rel=np.median(relative,axis=0);sg=np.median(margins,axis=0);spr=np.median(spread,axis=0);global_scale=max(np.median(K),np.median(R),1e-12)
 # Use K (kth distance) as support coverage; response is an explicit local soft-ball
 # cost-increase witness. No test-based normalization in production: global_scale
 # from TRAINING local radius only, not test. Discard unused median(K).
 global_scale=max(np.median(R),1e-12)
 return {'knn':K,'local_resp':inc,'local_signed':sg,'local_joint':K+inc,'local_joint_radius':K+inc+0.5*spr,'local_relative':K/global_scale+rel,'local_margin_joint':K+sg,'local_patch_radius':K+.5*spr}

def evaluate(X,V,T,yv,yt):
 out={};records=[];Q=np.vstack([V,T]);n=len(X)
 for k in [3,5,10,20,30]:
  if k>=n:continue
  for method,s in local_scores(X,Q,k).items():
   r=dict(method=method,k=k,val_auc=auc(yv,s[:len(V)]),test_auc=auc(yt,s[len(V):]),test_ap=ap(yt,s[len(V):]));records.append(r)
   if method not in out or r['val_auc']>out[method]['val_auc']+1e-12:out[method]=r
 # fixed family selection excludes knn and simple radius ablation.
 out['new_selected']=max([out[m]for m in ['local_joint','local_joint_radius','local_relative','local_margin_joint']],key=lambda r:r['val_auc']);return out,records

def one(name,cont,rep):
 X,V,T,yv,yt=split(name,cont,rep);r,records=evaluate(X,V,T,yv,yt);return dict(dataset=name,contamination=cont,rep=rep,n=len(X),selected=r,records=records)
if __name__=='__main__':
 names=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment'];jobs=[(name,c,r)for r in [1,2,3,4,5]for c in [.05,.1,.15,.2]for name in names]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4)as ex:
  futs={ex.submit(one,*j):j for j in jobs}
  for f in concurrent.futures.as_completed(futs):
   j=futs[f]
   try:r=f.result()
   except Exception as e:r=dict(dataset=j[0],contamination=j[1],rep=j[2],error=repr(e))
   with open('local_witness_screen.jsonl','a')as o:o.write(json.dumps(r)+'\n')
   print(j,'ok'if 'selected'in r else r['error'],flush=True)
