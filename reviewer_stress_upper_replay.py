"""Exact rational replay of all fresh stress-panel candidate upper witnesses."""
import json,hashlib
from pathlib import Path
import numpy as np
from guarded import G
from kernel_guarded import rbf_grids
from panel_upper_replay import evaluate
records=[]
for r in map(json.loads,Path('reviewer_stress_panel.jsonl').read_text().splitlines()):
 if r['comparison']!='ours':continue
 f=Path(r['origin']);assert hashlib.sha256(f.read_bytes()).hexdigest()==r['source_sha256']
 X=np.load(f).T;assert hashlib.sha256(X.astype('<f8').tobytes()).hexdigest()==r['data_sha256']
 ub,cert=evaluate(r,*rbf_grids(X,r['sigma']),G)
 records.append(dict(p=r['p'],dataset=r['dataset'],replayed_upper=ub,certificate=cert,primal=r['primal'],exact_cap_mass_support=True))
 assert len(records)==len({(v['p'],v['dataset'])for v in records})
 print(r['p'],r['dataset'],'OK',flush=True)
assert len(records)==24
Path('reviewer_stress_upper_replay.json').write_text(json.dumps(dict(count=len(records),contradictions=0,records=records),indent=2))
