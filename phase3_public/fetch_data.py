import urllib.request,hashlib,json,concurrent.futures
from pathlib import Path
base=Path('phase3_public');commit='3dac8221081e190f157d78e93bfa8867f90d0965';names=['6_cardio','12_fault','25_musk','36_speech','44_Wilt','35_SpamBase']
def get(name):
 url=f'https://raw.githubusercontent.com/Minqi824/ADBench/{commit}/adbench/datasets/Classical/{name}.npz';p=base/(name+'.npz')
 try:
  b=urllib.request.urlopen(url,timeout=45).read();p.write_bytes(b);return dict(name=name,url=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),git_blob=hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest())
 except Exception as e:return dict(name=name,url=url,error=repr(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=4)as e:r=list(e.map(get,names))
print(r);(base/'data_manifest.json').write_text(json.dumps(r,indent=2))
