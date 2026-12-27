import os,time,io,sys,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
w=Path(__file__).resolve().parent
base=w.parent/'data/DIV2K'
cache=Path('/tmp')/('n2s-e600-'+os.uname().nodename)
def save(i):
 dest=cache/f'{i:04d}.npy'
 if dest.is_file():return
 src=base/('DIV2K_train_HR' if i<=800 else 'validation_HR_full')/f'{i:04d}.png'
 with Image.open(io.BytesIO(src.read_bytes())) as im:a=np.array(im.convert('RGB'),dtype=np.uint8)
 temp=dest.with_suffix('.part')
 with temp.open('wb') as f:np.save(f,a)
 os.replace(temp,dest)
if __name__=='__main__':
 os.umask(0o077);cache.mkdir(mode=0o700,exist_ok=True)
 start=time.monotonic()
 ids=list(np.random.default_rng(42171).permutation(800)+1)+list(range(801,901))
 with ThreadPoolExecutor(9) as ex:
  for k,_ in enumerate(ex.map(save,ids),1):
   if k%25==0:print(k,round(time.monotonic()-start,1),flush=True)
