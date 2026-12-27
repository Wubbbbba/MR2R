from pathlib import Path
from types import SimpleNamespace
import torch, numpy as np, json, gc, hashlib
from fixed_observations import derive_seed
import train600 as tr
import eval600 as ev
import noise_models as nm
GRID=json.loads(Path('grid.json').read_text())
assert len(GRID)==6 and all(len(set(t))==9 and min(t)>0 and all(round(v,2)==v for v in t) for t in GRID.values())
assert (tr.train_candidates.LOW,tr.train_candidates.HIGH,nm.LOW,nm.HIGH,ev.LOW,ev.HIGH)==(0,1,0,1,0,1)
assert [tr.learning_rate(i) for i in (1,200,201,330,331,600)]==[.001,.001,.0001,.0001,.00001,.00001]
class Scenes:
 def __init__(self,rows,clean,key,params,manifest,train):
  self.rows=rows if clean else [(None,y) for _,y in rows]
  self.train=train
  self.scale=params['gamma'] if key.startswith('gp_') else 1.
  self.manifest_sha256=manifest
  assert len(rows)==(800 if train else 100)
 def set_epoch(self,e):self.epoch=e
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  x,y=self.rows[i]
  ident=i+(1 if self.train else 801)
  if self.train:
   r=np.random.default_rng(derive_seed('crop',0,self.epoch,ident))
   a,b=[int(r.integers(n-511)) for n in y.shape[:2]]
   y=y[a:a+512,b:b+512]
   if x is not None:x=x[a:a+512,b:b+512]
  def tensor(z):return torch.from_numpy(np.array(z.transpose(2,0,1),dtype=np.float32,order='C',copy=True))
  item=dict(id=ident,y=tensor(y))
  if self.scale!=1:item['y'].mul_(self.scale)
  if x is not None:item['x']=tensor(x).div_(255.)
  return item

def run(key,train,val,params,manifest):
 torch.backends.cudnn.benchmark=False
 torch.backends.cudnn.deterministic=True
 device=torch.device('cuda:0')
 torch.cuda.set_device(device)
 ev.ACTIVE_PARAMS=params
 kind=key.split('_')[0]
 root=Path('runs')/key
 grid=GRID[key]
 order=sorted(grid,key=lambda t: (abs(round(t-grid[2],3)),t))
 args=SimpleNamespace(kind=kind,device=str(device),seed=0,workers=0,smoke=False,params=params,runs=root.parent,prune_supervised=False)
 clean=Scenes(val,True,key,params,manifest,False)
 noisy=Scenes(val,False,key,params,manifest,False)
 training=Scenes(train,True,key,params,manifest,True)
 only_y=Scenes(train,False,key,params,manifest,True)
 def supervised(epoch):
  args.runs=root.parent
  args.kind=kind
  path=root/'supervised'
  ckpt=ev.snapshot(path,epoch)
  report=path/'validation'/f'e{epoch:03d}.json'
  res=ev.evaluate(args,clean,ckpt,epoch,None,'supervised',report)
  best=path/'best_validation.json'
  if not best.exists() or res['mean']['psnr_db']>ev.read_json(best)['psnr_db']:
   ev.atomic_checkpoint(ckpt,path/'checkpoint_best.pt')
   ev.write_json(best,{**res['identity'],**res['mean']})
  print('SUP_VALID',key,epoch,res['mean'],flush=True)
 args.callback=supervised
 plan=dict(key=key,manifest=manifest,params=params,queue=['supervised']+order,epochs=600,selection='intermediate selection by minimum mean Q at epoch 600 (5 draws per image)',validation_images=100)
 if (root/'plan.json').exists():assert ev.read_json(root/'plan.json')==plan
 ev.write_json(root/'plan.json',plan)
 for tau in [None]+order:
  sup=tau is None
  args.mode='supervised' if sup else 'self'
  args.tau=tau
  args.eval_every10=sup
  args.out=root/('supervised' if sup else 'tau%03d'%round(tau*100))
  args.out.mkdir(parents=True,exist_ok=True)
  ds=training if sup else only_y
  cfg=tr.config_for(args,ds)
  cfg.update(group=key,runner_sha256=ev.digest(Path(__file__)),stage_sha256=ev.digest(Path('stage.py')))
  assert cfg['epochs']==600 and cfg['lr_by_epoch']==[[1,200,.001],[201,330,.0001],[331,600,.00001]] and cfg['noise_parameters']==params
  print('START',key,args.mode,tau,flush=True)
  tr.run(args,ds,cfg,device)
  assert ev.snapshot(args.out,600).exists()
  gc.collect();torch.cuda.empty_cache()
 out=root/'formal_e600'
 qs={};weights={}
 for t in grid:
  p=round(t*100);name=f'tau{p:03d}'
  result=ev.evaluate(args,noisy,ev.snapshot(root/name,600),600,p,'q',out/(name+'_q.json'))
  qs[name]=result['mean']['q_mc5']
  weights[name]=result['identity']['weights_sha256']
 decision=dict(group=key,manifest=manifest,epoch=600,draws=5,scores=qs,weights=weights,selected=min(qs,key=qs.get))
 lock=out/'selection.json'
 if lock.exists():assert ev.read_json(lock)==decision
 else:ev.write_json(lock,decision)
 print('Q_LOCKED',decision,flush=True)
 for t in grid:
  p=round(t*100);name=f'tau{p:03d}'
  ck=ev.snapshot(root/name,600)
  assert ev.digest(ck)==weights[name]
  ev.evaluate(args,clean,ck,600,p,'clean',out/(name+'_clean.json'))

