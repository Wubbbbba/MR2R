import torch, numpy as np,sys,hashlib,json,time,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
assert len(sys.argv)==3 and sys.argv[2] in ('gg','pg','gp'), 'usage: generate.py TRAIN_FOLDER KIND'
sys.path.insert(0,str(ROOT/'src/mixed'/('gg' if sys.argv[2]=='gg' else 'pggp')))
from fixed_observations import source_pixels,derive_seed
torch.set_num_threads(1)
kinds=sys.argv[2:]
data=Path(sys.argv[1])
start=time.time()
def read(i):
 return source_pixels(data/f'{i:04}.png')
def draw(x,k,seed,gamma,sigma,ell):
 g=torch.Generator(device=x.device).manual_seed(seed)
 if k=='pg': y=torch.poisson(x/gamma,generator=g)*gamma
 else: y=torch._standard_gamma(torch.full_like(x,float(ell)),generator=g)*x/ell
 if k=='gp': return torch.poisson(y/gamma,generator=g)*gamma
 return y+sigma*torch.randn(y.shape,dtype=y.dtype,device=x.device,generator=g)
def run():
 sets={}
 for k in kinds:
  for level in ['base','quarter']:
   d=Path(k+'_'+level);d.mkdir(exist_ok=True)
   sets[k,level]=([],[],[],d)
 with ThreadPoolExecutor(4) as pool:
  jobs={}
  for i in range(1,801):
   for j in range(i,min(i+6,801)):
    if j not in jobs:jobs[j]=pool.submit(read,j)
   a=jobs.pop(i).result()
   assert a.min()>=0 and a.max()<=1
   ix=np.random.default_rng(2026120700+i).integers(0,a.size,size=4096)
   for (k,l),(ys,ms,rec,d) in sets.items():
    gpu=0
    x=torch.from_numpy(a).to('cuda:'+str(gpu))
    s=1 if l=='base' else .25
    seed=derive_seed('fixed-observation-v1',20261202 if s==1 else 20261209,k,'train',i)
    y=draw(x,k,seed,.25*s,.25*math.sqrt(s),int(4/s))
    if i==1: assert torch.equal(y,draw(x,k,seed,.25*s,.25*math.sqrt(s),int(4/s)))
    flat=y.reshape(-1)
    v=flat.double()
    ms.append([v.mean().item(),v.square().mean().item(),v.numel()])
    ys.append(flat[torch.from_numpy(ix).to(y.device)].cpu().numpy())
    rec.append([i,seed,hashlib.sha256(memoryview(y.cpu().numpy())).hexdigest()])
    del v,y,flat,x
   if i%40==0: print(i,time.time()-start,flush=True)
 for (k,l),(ys,ms,rec,d) in sets.items():
  assert np.isfinite(ms).all() and np.isfinite(ys).all()
  assert rec==json.loads((ROOT/'manifests'/(d.name+'.json')).read_bytes())['inputs'][:800]
  np.save(d/'sample.npy',ys);np.save(d/'moments.npy',ms)
  (d/'record.json').write_text(json.dumps(dict(kind=k,level=l,torch=torch.__version__,cuda=torch.version.cuda,ids_seeds_sha256=rec),indent=1))
 print('DONE',flush=True)
if __name__=='__main__':run()
