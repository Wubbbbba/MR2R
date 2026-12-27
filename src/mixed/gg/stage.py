import ctypes,os
os.environ["NUMPY_MADVISE_HUGEPAGE"]="0"
ctypes.CDLL(None).prctl(41,1,0,0,0)
import os,sys,time,hashlib,json,fcntl,math,gc
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from fixed_observations import derive_seed
torch.set_num_threads(1)
def digest(x):return hashlib.sha256(x).hexdigest()
def read(p):
 with Image.open(p) as im:return np.array(im.convert('RGB'),dtype=np.uint8)
def draw(x,k,seed,gamma,sigma,ell):
 g=torch.Generator(device=x.device).manual_seed(seed)
 if k=='pg': y=torch.poisson(x/gamma,generator=g)*gamma
 else: y=torch._standard_gamma(torch.full_like(x,float(ell)),generator=g)*x/ell
 if k=='gp': return torch.poisson(y/gamma,generator=g)*gamma
 return y+sigma*torch.randn(y.shape,dtype=y.dtype,device=x.device,generator=g)
def stage(key):
 k,l=key.split('_')
 s={'quarter':.25,'base':1.}[l]
 par=dict(gamma=.25*s,sigma=.25*math.sqrt(s),ell=int(4/s))
 seed0=20261202 if s==1 else 20261209
 base=Path('../../data/DIV2K')
 val='DIV2K_valid_HR' if k=='gg' else 'validation_HR_full'
 obs=Path('../scalar')/key/'record.json'
 record=json.loads(obs.read_text())
 assert record['kind']==k and record['level']==l
 rows=record['ids_seeds_sha256']
 assert len(rows)==800
 tr=[];va=[];hashes=[]
 print('STAGE',key,par,torch.__version__,time.ctime(),flush=True)
 with ThreadPoolExecutor(2) as pool:
  jobs={}
  for i in range(1,901):
   for j in range(i,min(i+3,901)):
    if j not in jobs:jobs[j]=pool.submit(read,base/('DIV2K_train_HR' if j<=800 else val)/f'{j:04d}.png')
   x=jobs.pop(i).result()
   assert min(x.shape[:2])>=512
   seed=derive_seed('fixed-observation-v1',seed0,k,'train' if i<=800 else 'val',i)
   y=draw(torch.from_numpy(x.astype(np.float32)/255.).cuda(),k,seed,**par).cpu().numpy()
   h=digest(memoryview(y))
   if i<=800:assert [i,seed,h]==rows[i-1],(i,'fixed Y hash mismatch',h,rows[i-1])
   hashes.append([i,seed,h])
   if k=='gp':
    counts=y/par['gamma']
    assert counts.max()<65536
    y=counts.astype(np.uint16)
   (tr if i<=800 else va).append((x,y))
   if i==1 or i%100==0:print('RAM',key,i,time.ctime(),flush=True)
 out=Path('runs')/key;out.mkdir(parents=True,exist_ok=True)
 raw=json.dumps(dict(key=key,params=par,inputs=hashes),sort_keys=True).encode()
 fp=out/'fixed_y.json'
 if fp.exists():assert raw==fp.read_bytes()
 else:fp.write_bytes(raw)
 return tr,va,par,digest(raw)
def main():
 keys=sys.argv[1:]
 lock=open(keys[0]+'.lock','a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for key in keys:
  data=stage(key)
  while not Path('LAUNCH').exists():time.sleep(2)
  from runner import run
  run(key,*data)
  del data
  gc.collect();torch.cuda.empty_cache()
  print('GROUP_DONE',key,flush=True)
if __name__=='__main__':main()

