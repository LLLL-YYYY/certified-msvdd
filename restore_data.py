"""Restore public source data using the saved immutable hashes."""
import argparse,hashlib,json,subprocess,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def author(fetch):
 m=json.loads((ROOT/'author_source_manifest.json').read_text());dest=ROOT/'author_source'
 if not dest.exists():
  if not fetch:raise RuntimeError('Missing author_source; use --fetch to restore the pinned public source')
  subprocess.run(['git','clone',m['url'],str(dest)],check=True)
  subprocess.run(['git','-C',str(dest),'checkout','--detach',m['commit']],check=True)
 for rel,want in m['files'].items():
  p=dest/rel
  assert p.is_file()and sha(p)==want,('original repository hash mismatch',rel)
 print('Original source verified:',len(m['files']),m['commit'])
def public(dirname,fetch):
 m=json.loads((ROOT/dirname/'data_manifest.json').read_text());base=ROOT/dirname
 for r in m:
  p=base/(r['name']+'.npz')
  if not p.exists():
   if not fetch:raise RuntimeError(f'Missing {p.name}; use --fetch')
   with urllib.request.urlopen(r['url'],timeout=120)as resp:b=resp.read()
   assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256'],('download hash mismatch',r['name'])
   if r.get('git_blob'):assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==r['git_blob']
   temp=p.with_suffix('.verified.tmp');temp.write_bytes(b);temp.replace(p)
  assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],('public data hash mismatch',p)
 print(dirname,len(m),'verified')
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--fetch',action='store_true');args=q.parse_args()
 author(args.fetch)
 for d in ['new_public','phase3_public']:public(d,args.fetch)
