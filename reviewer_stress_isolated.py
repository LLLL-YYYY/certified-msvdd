"""Resume the fixed list in isolated processes after one SCIP native-heap abort."""
import json,subprocess,sys,time
from pathlib import Path
p=Path('reviewer_stress_panel.jsonl')
NAMES=['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']
done={(r['p'],r['dataset'])for r in map(json.loads,p.read_text().splitlines())if r['comparison']=='scip_stress'}
for P in [2,3,4]:
 for name in NAMES:
  if (P,name) in done:continue
  print('ISOLATED CASE',P,name,flush=True)
  try:
   r=subprocess.run([sys.executable,'-u','reviewer_stress_panel.py',str(P),name],timeout=100)
   status=r.returncode
  except subprocess.TimeoutExpired:status='external_timeout'
  with open('reviewer_stress_isolated_status.jsonl','a')as f:f.write(json.dumps(dict(p=P,dataset=name,status=status))+'\n')
  print('ISOLATED STATUS',P,name,status,flush=True)
