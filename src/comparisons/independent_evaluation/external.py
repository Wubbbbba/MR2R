import csv,os,sys,time,io,math,statistics,json,hashlib,fcntl
from pathlib import Path
import numpy as np
import torch
import noise_models as nm
import eval600 as ev
from train_candidates import DnCNN
sha=lambda b:hashlib.sha256(b).hexdigest()
P=json.loads(Path('protocol.json').read_bytes())
ph=sha(Path('protocol.json').read_bytes())
assert P['J']==30 and torch.cuda.device_count()==1
for f,h in P['implementation'].items():assert sha(Path(f).read_bytes())==h
torch.set_num_threads(1)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
def log(*s):print(time.strftime('%F %T',time.gmtime()),*s,flush=True)
def put(p,obj):
 tmp=p.with_suffix('.tmp'+str(os.getpid()))
 tmp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True))
 os.replace(tmp,p)
def get(p):return json.loads(p.read_bytes())
def loadmodel(g,t):
 raw=Path('weights',g+'_'+t+'.pt').read_bytes()
 assert sha(raw)==P['groups'][g]['models'][t]
 m=DnCNN()
 m.load_state_dict(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)['model'])
 return m.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
def tensor(a):return torch.from_numpy(a).cuda().permute(2,0,1).unsqueeze(0).contiguous()
def noisy(ds,i,g):
 a=np.load(f'Y/{ds}_{i}_{g}.npy')
 assert sha(a.tobytes())==P['images'][ds][i]['observations'][g]['Y']
 return tensor(a)
def forward(y,g,t,ds,i,model):
 if t=='supervised':return ev.tiled(model,y),None
 k=g.split('_')[0]
 tau=int(t[3:])/100
 v=torch.zeros_like(y)
 cross=0.
 for j in range(30):
  seed=nm.stable_seed(P['seed'],'external-aux-v1',ds,g,i,j)
  z,target=nm.make_pair(y,k,tau,P['groups'][g]['params'],seed,24 if k=='gg' else 8)
  f=ev.tiled(model,z)
  v.add_(f)
  cross+=(f*target).mean(dtype=torch.float64)
 v=v/30
 q=float(v.square().mean(dtype=torch.float64)-2*cross/30)
 assert math.isfinite(q)
 return v,q
def key(ds,g,t):return f'{ds}_{g}_{t}'
def score(ds,g,t):
 name=key(ds,g,t)
 dest=Path('scores',name+'.json')
 if dest.exists():return
 start=time.monotonic()
 model=loadmodel(g,t)
 rows={}
 out=Path('pred',name)
 out.mkdir(exist_ok=True)
 log('start',name)
 for i in P['images'][ds]:
  p=out/(i+'.npy')
  rp=out/(i+'.json')
  if rp.exists() and p.exists():
   rows[i]=get(rp)
   assert rows[i]['protocol']==ph and sha(np.load(p).tobytes())==rows[i]['sha']
   continue
  y=noisy(ds,i,g)
  torch.cuda.synchronize()
  st=time.monotonic()
  v,q=forward(y,g,t,ds,i,model)
  torch.cuda.synchronize()
  elapsed=time.monotonic()-st
  v=v.cpu().numpy()
  assert np.isfinite(v).all()
  np.save(p,v)
  rows[i]=dict(Q=q,sha=sha(v.tobytes()),seconds=elapsed,protocol=ph)
  put(rp,rows[i])
  if len(rows)==1 or len(rows)%10==0:log(name,len(rows),round(elapsed,2))
 put(dest,rows)
 log('done',name,round(time.monotonic()-start,1))
def lock_choices():
 selections={}
 for ds in P['images']:
  for g,en in P['groups'].items():
   means={}
   refs={}
   for t in en['models']:
    if t=='supervised':continue
    p=Path('scores',key(ds,g,t)+'.json')
    if not p.exists():return False
    r=get(p)
    assert set(r)==set(P['images'][ds]) and all(x['protocol']==ph for x in r.values())
    means[t]=statistics.mean(x['Q'] for x in r.values())
    refs[t]=sha(p.read_bytes())
   assert len(means)==9
   selections[ds+'_'+g]=dict(Q=means,chosen=min(means,key=lambda t:(means[t],t)),div2k=en['div2k'],files=refs)
 lock=Path('locked_choices.json')
 spec=dict(protocol=ph,selections=selections)
 with open('locks/global.lock','a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  if not lock.exists():
   put(lock,spec)
   log('Q LOCKED',sha(lock.read_bytes()))
  assert get(lock)==spec
 return True
def measure(ds,g,t):
 name=key(ds,g,t)
 dest=Path('metrics',name+'.json')
 if dest.exists():return
 lock=Path('locked_choices.json')
 assert lock.exists() and get(lock)['protocol']==ph
 if t=='supervised':score(ds,g,t)
 src=Path('scores',name+'.json')
 if t!='supervised':assert sha(src.read_bytes())==get(lock)['selections'][ds+'_'+g]['files'][t]
 rows=get(src)
 for i,r in rows.items():
  v=np.load(f'pred/{name}/{i}.npy')
  assert sha(v.tobytes())==r['sha']
  pred=torch.from_numpy(v).cuda()
  a=np.load(f'X/{ds}_{i}.npy')
  assert sha(a.tobytes())==P['images'][ds][i]['X']
  x=tensor(a).float().div_(255)
  assert pred.shape==x.shape
  raw=float((pred-x).square().mean(dtype=torch.float64))
  r.update(raw_mse=raw,**ev.metrics(pred,x,nm))
 put(dest,rows)
 log('metrics',name)
def schedule(tasks,func,folder):
 for ds,g,t in tasks:
  name=key(ds,g,t)
  with open('locks/'+name+'.lock','a') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if not Path(folder,name+'.json').exists():func(ds,g,t)
@torch.inference_mode()
def main():
 tasks=[(d,g,t) for d in ('Kodak24','CBSD68') for g in ('pg_quarter','pg_base','gp_quarter','gp_base','gg_quarter','gg_base') for t in sorted(P['groups'][g]['models']) if t!='supervised']
 assert len(tasks)==108
 log('begin',ph,os.environ['CUDA_VISIBLE_DEVICES'],torch.cuda.get_device_name())
 while not lock_choices():
  schedule(tasks,score,'scores')
  if not lock_choices():time.sleep(3)
 tasks+=[(ds,g,'supervised') for ds in P['images'] for g in P['groups']]
 schedule(tasks,measure,'metrics')
 log('finished worker')
if __name__=='__main__':main()
