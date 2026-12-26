"""Independent rational replay of all recorded candidate full upper witnesses.
Run AFTER all timed comparisons; reconstruct each input using recorded hashes,
source rows, and column selection. No fitting, no test labels."""
from pathlib import Path
from fractions import Fraction as F
import json,hashlib,math
import numpy as np
from guarded import G
from kernel_guarded import rbf_grids
def input_X(r):
 f=Path(r['origin']);assert hashlib.sha256(f.read_bytes()).hexdigest()==r['source_sha256']
 if r['panel']=='C':
  X=np.load(f,allow_pickle=False)['X'].astype(float)[r['seed_indices']]
  cols=r['retained_features'];X=X[:,cols];lo=X.min(0);hi=X.max(0);assert (hi>lo).all()
  X=(X-lo)*2/(hi-lo)-1
 else:X=np.load(f).T
 assert hashlib.sha256(X.astype('<f8').tobytes()).hexdigest()==r['data_sha256']
 return X
def evaluate(r,Dlo,Dhi,grid):
 n=r['n'];C=F(str(r['C']));masks=[int(x)for x in r['assignment_masks']];assert len(masks)==r['p'];union=0
 for s in masks:assert union&s==0;union|=s
 assert union==(1<<n)-1 and min(s.bit_count()for s in masks)>=-(-C.denominator//C.numerator)
 ub=F(0)
 for j,w in enumerate(r['beta_witnesses']):
  ix,wg,den=w['indices'],w['weights'],w['denominator'];assert set(ix)=={k for k in range(n)if masks[j]>>k&1} and len(ix)==len(wg)==len(set(ix))
  assert sum(wg)==den and all(0<=F(v,den)<=C for v in wg)
  R=F(float(r['radii'][j]));assert R>=0;ub+=R
  nz=[(i,v)for i,v in zip(ix,wg)if v];M=sum(int(Dlo[i,l])*u*v for i,u in nz for l,v in nz)
  for i in ix:
   ds=F(sum(int(Dhi[i,h])*v for h,v in nz),grid*den)-F(M,2*grid*den*den);ub+=C*max(F(0),ds-R)
 cert=F(r['upper_exact_numerator'],r['upper_exact_denominator'])
 assert ub<=cert and float(cert)<=r['primal']+1e-12,(r['dataset'],r['comparison'],float(ub),float(cert),r['primal'])
 return float(ub),float(cert)
if __name__=='__main__':
 from collections import defaultdict
 groups=defaultdict(list)
 for file in ['phase5_panel_results.jsonl','phase6_panel_results.jsonl']:
  for r in map(json.loads,open(file)):
   if r['comparison']!='scip':groups[r['data_sha256'],r['sigma']].append(r)
 out=[]
 for key,rr in groups.items():
  X=input_X(rr[0]);grid=rbf_grids(X,rr[0]['sigma'])
  for r in rr:
   assert input_X(r).shape==X.shape
   ub,cert=evaluate(r,*grid,G)
   out.append(dict(panel=r['panel'],dataset=r['dataset'],level=r['level'],rep=r['rep'],C=r['C'],p=r['p'],method=r['comparison'],replayed_upper=ub,recorded_certificate=cert,recorded_primal=r['primal'],exact_cap_mass_support=True))
   print(r['panel'],r['dataset'],r['comparison'],'OK',flush=True)
 json.dump(dict(count=len(out),contradictions=0,records=out),open('panel_upper_replay.json','w'),indent=2)
