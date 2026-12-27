from pre import *
import os,time,math,statistics
key=sys.argv[1]
src,ck,cfg,records,prior=audit(key)
sys.path.insert(0,str(src))
import run
import torch,numpy as np
from PIL import Image
from observations import params,seed_for,verify_manifest
from formal import DnCNN,draw,stable_seed,atomic_write,write_json,tiled
from experiment import score,protocol,read_state
from calibration import CROPS
from layerwise_bn import calibrate
from methods import n2s_input,masked_prediction
card=os.environ['CUDA_VISIBLE_DEVICES']
assert __debug__ and card.isdigit() and torch.cuda.device_count()==1
assert cfg==protocol(key,'noise2self') and verify_manifest(key,records)==cfg['manifest']
torch.set_num_threads(1);torch.cuda.set_device(0)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
work=w/key
work.mkdir(exist_ok=True)
start=time.monotonic()
def log(*a):print(time.strftime('%F %T',time.gmtime()),card,key,*a,'elapsed',round(time.monotonic()-start,1),flush=True)
def image(i):
 p=root/'data'/'DIV2K'/('DIV2K_train_HR' if i<=800 else 'validation_HR_full')/f'{i:04d}.png'
 from cache import cache
 path=cache/f'{i:04d}.npy'
 for _ in range(80):
  if path.is_file():break
  time.sleep(0.5)
 if path.is_file():x=np.load(path,allow_pickle=False)
 else:
  with Image.open(p) as im:x=np.array(im.convert('RGB'),dtype=np.uint8)
 sd=seed_for(key,i)
 y=draw(torch.from_numpy(x.astype(np.float32)/255.).cuda(),key[:2],sd,**params(key)).cpu().numpy()
 h=hashlib.sha256(y.tobytes()).hexdigest()
 assert [i,sd,h]==records[i-1],i
 if i<=800:return y
 return torch.from_numpy(y.transpose(2,0,1).copy()).unsqueeze(0).cuda(),torch.from_numpy(x.transpose(2,0,1).copy()).unsqueeze(0).cuda().float().div_(255.)
def data():
 rng=np.random.default_rng(42171)
 buf=np.empty((800,512,512,3),dtype=np.float32)
 ids=rng.permutation(800)+1
 for j,idx in enumerate(ids):
  i=int(idx);y=image(i)
  a,b=[int(rng.integers(0,n-511)) for n in y.shape[:2]]
  buf[j]=y[a:a+512,b:b+512]
  if j==0 or (j+1)%50==0:log('train crops',j+1,'/800')
 assert hashlib.sha256(memoryview(buf)).hexdigest()==CROPS[key]
 count=0
 for j,idx in enumerate(ids):
  gen=torch.Generator(device='cuda').manual_seed(stable_seed(0,'N2S-BN',int(idx)))
  u=torch.from_numpy(buf[j].transpose(2,0,1).copy()).unsqueeze(0).cuda()
  z,mask=n2s_input(u,gen)
  count+=int(mask.sum())
  buf[j]=z[0].permute(1,2,0).cpu().numpy()
 fraction=count/(800*512**2)
 assert abs(fraction-.04)<.0002
 log('crop hash verified, masked fraction',fraction)
 return torch.from_numpy(buf).permute(0,3,1,2),fraction,hashlib.sha256(memoryview(buf)).hexdigest()
def calib(model,meta):
 path=work/'masked_bn.pt'
 if not path.exists():
  cv=torch.backends.cudnn.allow_tf32;mm=torch.backends.cuda.matmul.allow_tf32
  try:
   torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
   inputs,frac,h=data()
   new,stats=calibrate(model,inputs,4,lambda j,x:log('BN',j,'/15'))
   assert len(stats)==15 and all(s['n']==800*512**2 for s in stats)
   for k,v in model.state_dict().items():
    if not k.endswith(('running_mean','running_var')):assert torch.equal(new.state_dict()[k],v)
   write_json(work/'stats.json',dict(meta=meta,mask_fraction=frac,input_sha256=h,layers=stats))
   atomic_write(path,lambda f:torch.save(dict(model=new.state_dict(),meta=meta),f))
  finally:
   torch.backends.cudnn.allow_tf32=cv;torch.backends.cuda.matmul.allow_tf32=mm
 else: log('reuse calibrated checkpoint')
 state=torch.load(path,map_location='cpu',weights_only=True)
 assert state['meta']==meta
 for k,v in model.state_dict().items():
  if not k.endswith(('running_mean','running_var')):assert torch.equal(v.cpu(),state['model'][k])
 model.load_state_dict(state['model'],strict=True)
 log('verified E600 learned weights unchanged')
 return model.eval(),sha(path)
@torch.inference_mode()
def test(model,meta):
 f=work/'progress.json'
 doc=obj(f) if f.exists() else dict(meta=meta,rows=[])
 assert doc['meta']==meta
 rows=doc['rows']
 assert [r['image_id'] for r in rows]==list(range(801,801+len(rows)))
 for i in range(801+len(rows),901):
  tic=time.monotonic();y,x=image(i)
  seed=stable_seed(0,'N2S-val',i);old=prior['rows'][i-801]
  assert old['mask_seed']==seed and old['y_sha256']==records[i-1][2]
  torch.cuda.synchronize();t0=time.monotonic()
  pred=masked_prediction(lambda z:tiled(model,z),y,seed)
  torch.cuda.synchronize();secs=time.monotonic()-t0
  res=score(pred,x)
  assert all(math.isfinite(v) for v in res.values()) and x.shape==pred.shape
  orig=old['original_masked25']
  rows.append(dict(image_id=i,y_sha256=old['y_sha256'],mask_seed=seed,orig=orig,masked_bn=res,
   delta_psnr=res['projected_psnr']-orig['projected_psnr'],delta_ssim=res['projected_ssim']-orig['projected_ssim'],
   forward_seconds=secs,total_seconds=time.monotonic()-tic))
  write_json(f,doc)
  if len(rows)<4 or len(rows)%5==0:log('eval',len(rows),'/100',round(secs,2),'s/image')
 assert len(rows)==100
 doc['means']={m:{k:statistics.mean(r[m][k] for r in rows) for k in ['projected_psnr','projected_ssim','projected_mse','raw_mse']} for m in ['orig','masked_bn']}
 doc['delta']={k:statistics.mean(r['delta_'+k] for r in rows) for k in ['psnr','ssim']}
 assert math.isclose(doc['means']['orig']['projected_psnr'],obj(w/'expected.json')[key]['psnr'],abs_tol=1e-9)
 write_json(work/'result.json',doc)
 log('DONE',doc['means'],doc['delta'])
def go():
 log('begin',torch.cuda.get_device_name(),cfg['torch'])
 state=read_state(ck,cfg)
 assert state['epoch']==600
 model=DnCNN();model.load_state_dict(state['model'],strict=True);model.cuda().eval().requires_grad_(False)
 meta=dict(group=key,epoch=600,source=sha(ck),raw_crop=CROPS[key],train=800,crop_seed=42171,mask_seed="stable_seed(0,'N2S-BN',image_id)",groups=25,phase=0,validation_seed="stable_seed(0,'N2S-val',image_id)",script=sha(Path(__file__)),source_code=cfg['source'])
 model,h=calib(model,meta)
 test(model,dict(**meta,calibrated=h))
if __name__=='__main__':
 with run.exclusive(w/(key+'.lock')),run.exclusive(src/'locks'/(key+'.lock')):
  go()
