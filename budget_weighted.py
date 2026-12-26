"""Budget-preserving heterogeneous dual caps with graph-concordant mode mass.
Training-only, explicitly DIFFERENT predictive objective; heuristic alternating
solver. Weighted-SVDD prior exists; test whether budget+mode constraints help.
"""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,time,concurrent.futures
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from response_screen import split,auc,ap

def prior_weights(X):
 D=cdist(X,X,'sqeuclidean');n=len(X);k=min(n-1,max(3,min(10,int(np.sqrt(n)))));np.fill_diagonal(D,np.inf);near=np.argsort(D,axis=1,kind='stable')[:,:k];rad=np.sqrt(np.take_along_axis(D,near,axis=1)[:,-1]);indeg=np.bincount(near.ravel(),minlength=n);eps=max(1e-8,np.median(rad)*1e-4);ratio=np.log((rad+eps)/(np.median(rad[near],axis=1)+eps));graph=ratio+.5*np.log((k+1)/(indeg+1));global_rank=rankdata(rad)/n;graph_rank=rankdata(graph)/n
 def w(r):z=1-.8*r*r;return z/z.mean()
 return {'unit':np.ones(n),'radius_weight':w(global_rank),'graph_concordance':w(graph_rank)}
def wb(D,C):
 m=min(1.,float(C.sum()));a=C*(m/C.sum());g=D@a/m
 if m<C.sum()-1e-12:
  for _ in range(160):
   i=int(np.argmax(np.where(a<C-1e-12,g,-np.inf)));j=int(np.argmin(np.where(a>1e-12,g,np.inf)));df=g[i]-g[j]
   if df<1e-8 or i==j:break
   den=2*D[i,j]/m;z=min(C[i]-a[i],a[j],df/den if den>0 else np.inf)
   if z<1e-14:break
   a[i]+=z;a[j]-=z;g+=z*(D[:,i]-D[:,j])/m
 beta=a/a.sum();v=beta@D@beta/2;dst=np.maximum(0,D@beta-v);R=np.r_[0.,np.sort(dst)];obj=R+(np.maximum(0,dst[None,:]-R[:,None])*C[None,:]).sum(axis=1);k=int(obj.argmin());return beta,float(v),float(R[k]),float(obj[k])
def repair(cost,lab,caps,threshold):
 if threshold<=0:return lab
 n,p=cost.shape;lab=lab.copy();m=np.bincount(lab,weights=caps,minlength=p)
 for _ in range(n*p):
  j=int(m.argmin())
  if m[j]>=threshold-1e-9:return lab
  candidate=np.flatnonzero((lab!=j)&(m[lab]-caps>=threshold-1e-9))
  if not len(candidate):return None
  delta=(cost[candidate,j]-cost[candidate,lab[candidate]])/caps[candidate];i=int(candidate[delta.argmin()]);m[lab[i]]-=caps[i];lab[i]=j;m[j]+=caps[i]
 return None

def fit(D,caps,p,threshold,initials):
 cache={};best=None;bo=np.inf;n=len(D)
 if caps.sum()<p*threshold-1e-9:return None
 for lab in initials:
  l=lab.copy();cost=np.ones((n,p));cost[np.arange(n),l]=0;l=repair(cost,l,caps,threshold)
  if l is None:continue
  for _ in range(20):
   ix=[np.flatnonzero(l==j)for j in range(p)];ix=[x for x in ix if len(x)];fs=[]
   if threshold and(len(ix)!=p or any(caps[s].sum()<threshold-1e-9 for s in ix)):break
   for s in ix:
    key=tuple(s)
    if key not in cache:cache[key]=wb(D[np.ix_(s,s)],caps[s])
    fs.append(cache[key])
   obj=sum(f[3]for f in fs);ms=np.column_stack([D[:,s]@f[0]-f[1]-f[2]for s,f in zip(ix,fs)]);cost=np.maximum(0,ms)*caps[:,None]
   if obj<bo:bo=obj;best=(ix,fs)
   new=repair(cost,cost.argmin(axis=1),caps,threshold)
   if new is None or np.array_equal(l,new)or len(ix)!=p:break
   l=new
 return best

def evaluate(X,V,T,yv,yt):
 n=len(X);Q=np.vstack([V,T]);D0=cdist(X,X,'sqeuclidean');Dq0=cdist(Q,X,'sqeuclidean');med=max(1e-9,np.median(D0));ini={p:[KMeans(n_clusters=p,n_init=1,random_state=r).fit_predict(X)for r in [0,1]]for p in [1,2,3]};sel={};records=[]
 for name,w in prior_weights(X).items():
  for mode in ['unconstrained','support_mass']:
   threshold=0 if mode=='unconstrained' else 1.
   for fac in [None,1.]:
    D=D0 if fac is None else 2*(-np.expm1(-D0/med));Dq=Dq0 if fac is None else 2*(-np.expm1(-Dq0/med))
    for p in [1,2,3]:
     for C in [.05,.1,.2]:
      model=fit(D,w*C,p,threshold,ini[p]);
      if model is None:continue
      ix,fs=model;R=np.array([f[2]for f in fs]);ms=np.column_stack([Dq[:,s]@f[0]-f[1]-f[2]for s,f in zip(ix,fs)]);scale=max(np.median(R)*.25,1e-8)
      for scorer,score in [('raw',ms.min(axis=1)),('relative',(ms/np.maximum(R,scale)).min(axis=1))]:
       key=name+'_'+mode+'_'+scorer;v=auc(yv,score[:len(V)]);r=dict(method=key,C=C,p=p,kernel='linear'if fac is None else 'rbf',val_auc=v,test_auc=auc(yt,score[len(V):]),test_ap=ap(yt,score[len(V):]));records.append(r)
       if key not in sel or v>sel[key]['val_auc']+1e-12:sel[key]=r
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
   with open('budget_weighted_screen.jsonl','a')as o:o.write(json.dumps(r)+'\n')
