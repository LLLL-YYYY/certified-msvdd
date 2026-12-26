"""Center-free soft-ball witness branch and bound, exploratory implementation.
The lower bound uses a feasible capped dual vector, not the solver's optimum.
"""
import os,time,math,json,itertools
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

class Solver:
 def __init__(self,X,C,p,limit=8,lookahead=True):
  self.X=X;self.D=cdist(X,X,'sqeuclidean');self.C=C;self.p=p;self.n=len(X);self.limit=limit;self.lookahead=lookahead;self.cache={};self.ub=float('inf');self.best=None;self.nodes=0;self.open=0;self.deadline=0;self.eps=max(1e-9,self.D.max()*1e-8);self.tree_lb=float('inf')
 def fit(self,S):
  if S in self.cache:return self.cache[S]
  ind=np.array([i for i in range(self.n) if S>>i&1],dtype=int);s=len(ind);C=self.C
  if not s: return (0.,0.,np.zeros(self.X.shape[1]),0.,ind,np.zeros(0))
  D=self.D[np.ix_(ind,ind)];m=min(1.,s*C);a=np.full(s,m/s);g=D@a/m
  if m<s*C-1e-12:
   for it in range(1000):
    i=int(np.argmax(np.where(a<C-1e-13,g,-np.inf)));j=int(np.argmin(np.where(a>1e-13,g,np.inf)));diff=g[i]-g[j]
    if diff<1e-10 or i==j:break
    denom=2*D[i,j]/m;delta=min(C-a[i],a[j],diff/denom if denom>0 else np.inf)
    if delta<1e-15:break
    a[i]+=delta;a[j]-=delta;g+=delta*(D[:,i]-D[:,j])/m
  # For floating-point safety make a dual vector with sum <=1 and every coordinate <=C.
  a=np.clip(a,0,C); a*=min(1.,1./a.sum());m=a.sum()
  center=a@self.X[ind]/m
  dst=np.sum((self.X[ind]-center)**2,axis=1)
  choices=np.r_[0.,np.sort(dst)];obj=choices+C*np.maximum(0,dst[None,:]-choices[:,None]).sum(axis=1); k=obj.argmin()
  lo=float(a@D@a/(2*m));hi=float(obj[k]);R=float(choices[k]);ret=(max(0,lo-self.eps),hi,center,R,ind,a)
  self.cache[S]=ret;return ret
 def state(self,masks):
  fits=[self.fit(s) for s in masks];lo=sum(f[0] for f in fits);uc=sum(f[1] for f in fits)
  return fits,lo,uc
 def update(self,masks):
  fits,_,_=self.state(masks); centers=np.array([f[2] for f in fits if len(f[4])]);R=np.array([f[3] for f in fits if len(f[4])]);
  if not len(centers):return
  ub=float(R.sum()+self.C*np.maximum(0,(cdist(self.X,centers,'sqeuclidean')-R).min(axis=1)).sum())
  if ub<self.ub:self.ub=ub;self.best=(centers.copy(),R.copy(),list(masks))
 def warm(self):
  for k in range(1,self.p+1):
   for r in range(4):
    labels=KMeans(n_clusters=k,n_init=1,random_state=r).fit_predict(self.X);masks=[sum(1<<int(i) for i in np.flatnonzero(labels==j))for j in range(k)]
    for _ in range(25):
      self.update(masks); fits=[self.fit(s) for s in masks if s];centers=np.array([f[2] for f in fits]);R=np.array([f[3] for f in fits]); labels=(cdist(self.X,centers,'sqeuclidean')-R).argmin(axis=1);new=[sum(1<<int(i) for i in np.flatnonzero(labels==j))for j in range(len(fits))];new=[s for s in new if s]
      if sorted(new)==sorted(masks):break
      masks=new
 def extension(self,fit,inds):
  lo,hi,cen,R,ss,a=fit
  if not len(ss):return np.zeros(len(inds))
  mass=a.sum();newmass=min(1.,(len(ss)+1)*self.C)
  # feasible dual witness retaining the previous direction; total mass newmass, beta*x added.
  # for fixed beta, q=(m'-beta)/m; weighted variance q²*m*V/m' + q*beta*sum a_i D_ix /m'.
  # beta low bound ensures q<=1 (all old caps); beta high <=C and <=newmass.
  L=max(0,newmass-mass);U=min(self.C,newmass);base=float(a@self.D[np.ix_(ss,ss)]@a/(2*mass));cross=a@self.D[np.ix_(ss,inds)]
  # expression quadratic; solve max over endpoints and stationary if concave.
  # q=(newmass-beta)/mass; denominator m'.
  A=(base/mass-cross/mass)/newmass;B=(-2*newmass*base/mass+newmass*cross/mass)/newmass;K=newmass*base/mass
  def val(b):return A*b*b+B*b+K
  with np.errstate(divide='ignore',invalid='ignore'):
   vertex=np.clip(np.where(A<0,-B/(2*A),L),L,U)
  return np.maximum(lo,np.maximum(np.maximum(val(L),val(U)),val(vertex))-self.eps)
 def visit(self,masks,remaining,lb):
  if time.perf_counter()>self.deadline:self.open+=1;self.tree_lb=min(self.tree_lb,lb);return
  self.nodes+=1
  if lb>=self.ub-self.eps:self.tree_lb=min(self.tree_lb,lb);return
  if remaining==0:self.update(masks);self.tree_lb=min(self.tree_lb,lb);return
  fits,lb,uc=self.state(masks)
  if lb>=self.ub-self.eps:self.tree_lb=min(self.tree_lb,lb);return
  inds=np.array([i for i in range(self.n) if remaining>>i&1],dtype=int)
  if self.lookahead:
   ext=np.array([self.extension(f,inds)-f[0] for f in fits])
   if len(masks)<self.p:ext=np.vstack((ext,np.zeros(len(inds))))
   mins=ext.min(axis=0);v=int(mins.argmax());lower=lb+max(0,float(mins[v]));
   if lower>=self.ub-self.eps:self.tree_lb=min(self.tree_lb,lower);return
   # tie-break by greatest aggregate distance to already selected points
   if mins[v]<self.eps:
    sel=[i for f in fits for i in f[4]];v=int(self.D[np.ix_(inds,sel)].min(axis=1).argmax()) if sel else 0
  else:
   sel=[i for f in fits for i in f[4]];v=int(self.D[np.ix_(inds,sel)].min(axis=1).argmax()) if sel else 0
  i=int(inds[v]);rest=remaining^(1<<i);children=[]
  for j in range(len(masks)+(len(masks)<self.p)):
   nm=list(masks)
   if j==len(masks):nm.append(1<<i);bound=lb
   else:
    nm[j]|=1<<i;bound=lb-fits[j][0]+self.fit(nm[j])[0]
   children.append((bound,nm))
  for bound,nm in sorted(children,key=lambda t:t[0]):self.visit(nm,rest,bound)
 def run(self):
  start=time.perf_counter();self.deadline=start+self.limit;self.warm();i=int(np.argmax(self.D.max(axis=1)));self.visit([1<<i],((1<<self.n)-1)^(1<<i),0.)
  elapsed=time.perf_counter()-start
  lb=min(self.ub,self.tree_lb)
  return dict(mode='branch_witness' if self.lookahead else 'branch_plain',status='optimal_tol' if not self.open else 'timelimit',elapsed=elapsed,nodes=self.nodes,cache=len(self.cache),primal=self.ub,dual=lb,gap=(self.ub-lb)/max(1e-12,self.ub),centers=self.best[0].tolist(),radii=self.best[1].tolist())
if __name__=='__main__':
 from pathlib import Path
 import sys
 n=int(sys.argv[1]) if len(sys.argv)>1 else 18
 with open(f'bnb{n}.jsonl','w') as out:
  for name in ['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']:
   xfile=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'));x=np.load(xfile).T[:n]
   for C in [.15,.4]:
    for mode in [False,True]:
     sol=Solver(x,C,2,limit=5,lookahead=mode);r=sol.run();r.update(dataset=name,C=C,p=2,n=len(x),origin=str(xfile));out.write(json.dumps(r)+'\n');out.flush();print(name,C,r['mode'],r['status'],r['primal'],r['dual'],r['elapsed'],r['nodes'],flush=True)
