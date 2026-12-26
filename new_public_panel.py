"""Independent ADBench panel preregistered after Phase02 development results.
10 fixed datasets, ten stratified splits, train-only minmax, native contamination.
No test results influence validation choices. No claimed official ADBench protocol.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,json,concurrent.futures,time,hashlib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
import response_screen as rs
from local_witness import evaluate

def independent_split(name,cont,rep):
 a=np.load(Path('new_public')/(name+'.npz'),allow_pickle=False);X=a['X'].astype(float);y=a['y'].astype(int);ids=np.arange(len(X));tr,other=train_test_split(ids,train_size=.30,random_state=20261200+rep,stratify=y);v,t=train_test_split(other,train_size=2/7,random_state=20261300+rep,stratify=y[other]);lo=X[tr].min(axis=0);hi=X[tr].max(axis=0);scale=hi-lo;keep=scale>0
 if not keep.any():raise ValueError('constant training dataset')
 XX=(X[:,keep]-lo[keep])*2/scale[keep]-1
 return XX[tr],XX[v],XX[t],y[v]==1,y[t]==1

def one(name,rep):
 start=time.perf_counter();rs.split=independent_split;r=rs.one(name,0,rep);X,V,T,yv,yt=independent_split(name,0,rep);s,rec=evaluate(X,V,T,yv,yt);r['local_selected']=s;r['local_records']=rec;r['n_val']=len(V);r['n_test']=len(T);r['pos_val']=int(yv.sum());r['pos_test']=int(yt.sum());Q=np.vstack([V,T]);best=None
 for mf in [0.5,1.0]:
  for ms in [64,128,256]:
   model=IsolationForest(n_estimators=100,max_samples=min(ms,len(X)),max_features=mf,random_state=0,n_jobs=1).fit(X);z=-model.score_samples(Q);q=dict(method='iforest',max_features=mf,max_samples=ms,val_auc=rs.auc(yv,z[:len(V)]),test_auc=rs.auc(yt,z[len(V):]),test_ap=rs.ap(yt,z[len(V):]));
   if best is None or q['val_auc']>best['val_auc']+1e-12:best=q
 r['selected']['iforest']=best;r['elapsed']=time.perf_counter()-start;return r
if __name__=='__main__':
 names=['15_Hepatitis','21_Lymphography','29_Pima','37_Stamps','39_vertebral','40_vowels','46_WPBC','47_yeast','20_letter','7_Cardiotocography'];jobs=[(name,r)for r in range(1,11)for name in names]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4)as e:
  futures={e.submit(one,*j):j for j in jobs}
  for f in concurrent.futures.as_completed(futures):
   j=futures[f]
   try:r=f.result()
   except Exception as err:r=dict(dataset=j[0],rep=j[1],error=repr(err))
   with open('new_public_panel.jsonl','a')as o:o.write(json.dumps(r)+'\n')
   print(j,'ok'if 'selected'in r else r['error'],flush=True)
