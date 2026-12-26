"""Independent exact replay of prefix-cover lower certificate.
Uses rational pair sums, integer flooring, and independently verified
capacity assignment potentials. Does not optimize any single-ball fit.
"""
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np,json,gzip,hashlib
from guarded import G,Q
from kernel_guarded import rbf_grids
from occupancy_lower import H
from certified_capacity import certified_capacity
def verify(file):
 with gzip.open(file,'rt')as f:r=json.load(f)
 h=r['header'];n=h['n'];k=h['k'];C=Fr(str(h['C']));target=Fr(h['target_numerator'],h['target_denominator'])
 assert h['grid']==G and h['mass_denominator']==Q and k==-(-C.denominator//C.numerator)
 assert sorted(h['order'])==list(range(n)) and hashlib.sha256(Path(h['origin']).read_bytes()).hexdigest()==h['source_sha256']
 X=np.load(h['origin']).T;D,_=rbf_grids(X,h['sigma']);assert hashlib.sha256(D.astype('<i8').tobytes()).hexdigest()==h['Dlo_sha256']
 leaves=[x['prefix']for x in r['closed']]+r['open']+[x['prefix']for x in h['failed']]
 leaves.sort();assert all(z.startswith('0')and len(z)<=n and set(z)<={'0','1'}for z in leaves)
 assert all(not y.startswith(x)for x,y in zip(leaves,leaves[1:])), 'non-prefix-free cover'
 assert sum(1<<(n-len(z))for z in leaves)==1<<(n-1),'incomplete binary prefix partition'
 minbound=None;cache={}
 for w in r['closed']:
  prefix=w['prefix'];ids=[[i for i,z1 in zip(h['order'],prefix)if int(z1)==j]for j in (0,1)];U=h['order'][len(prefix):];rr=[max(0,k-len(v))for v in ids]
  if w['infeasible']:assert sum(rr)>len(U);continue
  assert sum(rr)<=len(U)
  f=[]
  for j in (0,1):
   q=w['weights'][j];assert len({i for i,z in q})==len(q) and all(i in ids[j]and 0<Fr(z,Q)<=C for i,z in q);m=sum(z for i,z in q);assert m<=Q
   val=Fr(sum(int(D[i,h1])*a*b for loc,(i,a)in enumerate(q)for h1,b in q[:loc]),Q*m*G)if m else Fr(0);f.append(val)
  d=sum(f)
  if not any(rr):bound=d
  elif sorted(rr)==[0,2]:
   j=rr.index(2);ix=ids[j];cross=D[np.ix_(U,ix)].sum(axis=1,dtype=np.int64);v=D[np.ix_(U,U)]+cross[:,None]+cross[None,:];np.fill_diagonal(v,np.iinfo(np.int64).max)
   internal=sum(int(D[i,l])for pos,i in enumerate(ix)for l in ix[:pos])
   bound=max(d,f[1-j]+Fr(internal+int(v.min()),k*k*G))
  else:
   pos=len(prefix)
   if pos not in cache:
    cache[pos]=np.column_stack([np.zeros(len(U),np.int64),np.cumsum(np.sort(D[np.ix_(U,U)],axis=1)[:,:min(k,len(U))],axis=1,dtype=np.int64)])
   P=cache[pos];const=0;rows=[]
   for j in (0,1):
    ix=ids[j];rj=rr[j]
    if rj==0:const+=int(f[j]*H);rows.append([0]*len(U));continue
    internal=sum(int(D[i,l])for pos,i in enumerate(ix)for l in ix[:pos])
    const+=internal*H//(k*k*G)
    cross=D[np.ix_(U,ix)].sum(axis=1,dtype=np.int64)
    rows.append([(2*int(c)+int(e))*H//(2*k*k*G)for c,e in zip(cross,P[:,rj])])
   rows.append([0]*len(U));bound=max(d,Fr(const+certified_capacity(rows,rr+[len(U)-sum(rr)]),H))
  assert bound>=target,(h['dataset'],prefix,float(bound),float(target),w['bound'])
  minbound=bound if minbound is None else min(minbound,bound)
 out=dict(dataset=h['dataset'],closed=h['closed'],open=h['open_count'],failed=len(h['failed']),coverage_partition_verified=True,all_pruned_witnesses_valid=True,target=float(target),min_verified_bound=float(minbound)if minbound is not None else None,global_target_certified=not r['open']and not h['failed'])
 print(out,flush=True);return out
if __name__=='__main__':
 results=[verify(p)for p in sorted(Path('.').glob('proof_ledger_*.json.gz'))]
 json.dump(results,open('proof_ledger_audit.json','w'),indent=2)
