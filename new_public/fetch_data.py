import urllib.request,hashlib,json,concurrent.futures
from pathlib import Path
base=Path('new_public');commit='3dac8221081e190f157d78e93bfa8867f90d0965';names=['15_Hepatitis','21_Lymphography','29_Pima','37_Stamps','39_vertebral','40_vowels','46_WPBC','47_yeast','20_letter','7_Cardiotocography']
def get(name):
 url=f'https://raw.githubusercontent.com/Minqi824/ADBench/{commit}/adbench/datasets/Classical/{name}.npz';p=base/(name+'.npz')
 try:
  b=urllib.request.urlopen(url,timeout=35).read();p.write_bytes(b);return dict(name=name,url=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
 except Exception as e:return dict(name=name,url=url,error=repr(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=4)as e:r=list(e.map(get,names))
print(r);(base/'data_manifest.json').write_text(json.dumps(r,indent=2))
