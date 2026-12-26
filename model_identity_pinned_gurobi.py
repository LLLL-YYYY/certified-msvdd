"""Author's immutable source, executed in memory, only modifying solve settings
and instrumenting the post-optimize logs. Mass tolerance retained as written."""
import time,json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
import gurobipy as gp
sys.path.insert(0,"author_source")
from msvdd_class import Instance
manifest=json.load(open("author_source_manifest.json"))
src=Path("author_source/msvdd_models.py").read_bytes()
assert hashlib.sha256(src).hexdigest()==manifest["files"]["msvdd_models.py"]
# Keep complete mathematical model exactly as distributed. Only control time,
# threads, tolerances and preserve bound/incumbent for timeout; compare timing
# with prior exact-unit-mass runs only descriptively, not same feasible region.
def capture(model):
 return dict(status=int(model.Status),solver_time=model.Runtime,nodes=model.NodeCount,dual=float(model.ObjBound),primal=float(model.ObjVal) if model.SolCount else None,gap=float(model.MIPGap) if model.SolCount else None,solution_count=int(model.SolCount),fingerprint=int(model.Fingerprint))
def run(X,C,sigma):
 s=src.decode().replace("model.Params.OutputFlag = 1","model.Params.OutputFlag = 0").replace("model.Params.TimeLimit = 3600","model.Params.TimeLimit = 5\n    model.Params.Threads = 1\n    model.Params.MIPGap = 1e-6\n    model.Params.FeasibilityTol = 1e-8")
 s=s.replace("model.optimize()","model.optimize()\n    return capture(model)")
 d=dict(capture=capture);exec(compile(s,"author_source/msvdd_models.py","exec"),d)
 st=time.perf_counter()
 try:r=d["Dualized_MSVDD"](Instance(X,len(X),0,0,None,p=2,C=C,kernel="rbf",sigma=sigma))
 except gp.GurobiError as e:r=dict(error=str(e),status="solver_error")
 r["elapsed"]=time.perf_counter()-st;return r
if __name__=="__main__":
 for q in map(json.loads,open("kernel_pilot.jsonl")):
  X=np.load(q["origin"]).T[:18];sigma=float(np.median(cdist(X,X,'sqeuclidean')))
  r=run(X,.2,sigma);r.update(dataset=q["dataset"],n=18,C=.2,p=2,sigma=sigma,source_commit=manifest["commit"],source_sha256=hashlib.sha256(src).hexdigest(),mode="pinned_author_tolerance_mass")
  print(json.dumps(r),flush=True)
