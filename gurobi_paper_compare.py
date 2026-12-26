from gurobi_compare import solve
from guarded import Guarded
from pathlib import Path
import numpy as np,json,time
for name in ['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']:
 f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'));X=np.load(f).T
 for n,C,p in [(18,.15,2),(18,.4,2),(len(X),.1,2)]:
  for mode in ['gurobi','guarded']:
   start=time.perf_counter()
   r=solve(X[:n],C,p,seconds=12,repo=False) if mode=='gurobi' else Guarded(X[:n],C,p,limit=12,lookahead=True).run()
   r.update(dataset=name,C=C,p=p,n=n,origin=str(f),total_elapsed=time.perf_counter()-start)
   with open('gurobi_paper_compare.jsonl','a') as fo:fo.write(json.dumps(r)+'\n')
   print(name,n,C,mode,r.get('status'),r.get('primal'),r.get('dual'),r.get('total_elapsed'),flush=True)
