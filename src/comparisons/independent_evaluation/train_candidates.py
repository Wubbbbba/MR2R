from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, random, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image, ImageDraw

LOW, HIGH = 0.0, 1.0
RANGE = HIGH - LOW

def seed_all(seed):
    random.seed(seed); np.random.seed(seed % (2**32-1)); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def stable_seed(base, *parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,(base,*parts))).encode()).digest()[:4], 'little')

def load_legacy(path):
    spec=importlib.util.spec_from_file_location('legacy_pairs', path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

class CropDataset(Dataset):
    def __init__(self, root, crop, count, seed, preload=False):
        self.paths=sorted(Path(root).glob('*.png'))[:count]; self.crop=crop; self.seed=seed; self.epoch=0
        if not self.paths: raise FileNotFoundError(root)
        self.preload = preload
        self.images = None
        if preload:
            # Cache images as uint8 and convert each image to float32 before cropping.
            self.images = []
            for p in self.paths:
                with Image.open(p) as im:
                    self.images.append(np.asarray(im.convert('RGB'), dtype=np.uint8).copy())
    def __len__(self): return len(self.paths)
    def set_epoch(self,e): self.epoch=e
    def __getitem__(self,i):
        if self.images is None:
            with Image.open(self.paths[i]) as im: a=np.asarray(im.convert('RGB'),dtype=np.float32)/255.
        else:
            a=self.images[i].astype(np.float32)/255.
        h,w,_=a.shape; c=self.crop
        if min(h,w)<c:
            im=Image.fromarray(np.uint8(a*255)).resize((max(c,w),max(c,h)),Image.Resampling.BICUBIC); a=np.asarray(im,dtype=np.float32)/255.; h,w,_=a.shape
        r=random.Random(stable_seed(self.seed,self.epoch,i)); top=r.randrange(h-c+1); left=r.randrange(w-c+1); a=a[top:top+c,left:left+c]
        if r.random()<.5:a=a[:,::-1]
        if r.random()<.5:a=a[::-1]
        return torch.from_numpy(a.copy()).permute(2,0,1)

class DnCNN(nn.Module):
    def __init__(self, depth=17, width=64):
        super().__init__(); layers=[nn.Conv2d(3,width,3,padding=1),nn.ReLU(inplace=True)]
        for _ in range(depth-2): layers += [nn.Conv2d(width,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(width,3,3,padding=1)]; self.body=nn.Sequential(*layers)
    def forward(self,x):
        u=(x-LOW)/RANGE
        return LOW+RANGE*(u-self.body(u))

def save_diag(model, legacy, params, args, device, out):
    # Visual diagnostics use the same DIV2K HR validation source as the
    # full-resolution evaluation.
    root=Path(args.div2k_validation_root); paths=sorted(root.glob('*.png'))
    if not paths:
        raise FileNotFoundError(f'No PNG validation images found in {root}')
    model.eval(); rows=[]; metrics=[]
    with torch.no_grad():
      for i,p in enumerate(paths):
        with Image.open(p) as im: a=np.asarray(im.convert('RGB'),dtype=np.float32)/255.
        x=(LOW+RANGE*torch.from_numpy(a).permute(2,0,1).unsqueeze(0)).to(device)
        y=legacy.observe(x,args.kind,params,stable_seed(args.seed,'diag_y',i)); zs=[]
        for j in range(5):
          z=legacy.test_input(y,args.kind,args.tau,params,stable_seed(args.seed,'diag_z',i,j)); zs.append(model(z).float())
        f=torch.stack(zs).mean(0).clamp(LOW,HIGH)
        if len(rows) < args.figure_count:
            rows.append((x,y.clamp(LOW,HIGH),f,p.name))
        def pscore(t): return 10*math.log10(RANGE**2/max(float((t.double()-x.double()).square().mean()),1e-15))
        metrics.append({'name':p.name,'noisy_psnr':pscore(y),'restored_psnr':pscore(f)})
    tile=384; canvas=Image.new('RGB',(tile*3,tile*len(rows)+34),'white'); d=ImageDraw.Draw(canvas)
    for c,l in enumerate(['Clean reference','Noisy observation','DnCNN restoration']):d.text((c*tile+5,8),l,fill='black')
    for r,(x,y,f,name) in enumerate(rows):
      for c,t in enumerate((x,y,f)):
        q=((t.cpu().clamp(LOW,HIGH)-LOW)/RANGE).squeeze(0).permute(1,2,0).numpy(); im=Image.fromarray(np.uint8(np.clip(q*255,0,255))).resize((tile,tile),Image.Resampling.LANCZOS); canvas.paste(im,(c*tile,34+r*tile))
      py,pf=pscore(y),pscore(f); d.text((tile+5,40+r*tile),f'{py:.2f} dB',fill='yellow',stroke_width=2,stroke_fill='black'); d.text((2*tile+5,40+r*tile),f'{pf:.2f} dB',fill='yellow',stroke_width=2,stroke_fill='black')
    canvas.save(out/'diagnostic.png'); return metrics

def main():
    ap = argparse.ArgumentParser(description='Train one mixed-noise allocation candidate.')
    ap.add_argument('--out', required=True)
    ap.add_argument('--div2k-root', required=True,
                    help='Directory containing the 800 DIV2K training images.')
    ap.add_argument('--div2k-validation-root', required=True,
                    help='Directory containing the 100 DIV2K validation images.')
    ap.add_argument('--noise-models',
                    default=str(Path(__file__).with_name('noise_models.py')),
                    help='Path to the model-specific pair-construction module.')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--kind', choices=['pg', 'gg', 'gp'], required=True)
    ap.add_argument('--tau', type=float, required=True)
    ap.add_argument('--noise-level', choices=['low', 'base', 'high'], default='base')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--train-count', type=int, default=800)
    ap.add_argument('--crop', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--decay-epoch', type=int, default=70)
    ap.add_argument('--quad-order', type=int, default=24)
    ap.add_argument('--figure-count', type=int, default=2)
    ap.add_argument('--preload', action='store_true')
    args = ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); latest=out/'checkpoint_latest.pt'; device=torch.device(args.device); torch.cuda.set_device(device); seed_all(args.seed)
    legacy=load_legacy(Path(args.noise_models)); params=legacy.noise_parameters(args.noise_level); ds=CropDataset(args.div2k_root,args.crop,args.train_count,args.seed,preload=args.preload); model=DnCNN().to(device); opt=torch.optim.Adam(model.parameters(),lr=args.lr); scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[args.decay_epoch],gamma=0.1); scaler=torch.amp.GradScaler('cuda'); start=0; history=[]
    if latest.exists():
      st=torch.load(latest,map_location=device,weights_only=False); model.load_state_dict(st['model']); opt.load_state_dict(st['optimizer']);
      if 'scheduler' in st: scheduler.load_state_dict(st['scheduler'])
      scaler.load_state_dict(st['scaler']); start=st['epoch']; history=st['history']; print(json.dumps({'event':'resume','epoch':start,'lr':opt.param_groups[0]['lr']}),flush=True)
    (out/'protocol.json').write_text(json.dumps({**vars(args),'noise_parameters':params,'noise_model':args.kind.upper(),'physical_range':[LOW,HIGH],'psnr_dynamic_range':RANGE,'architecture':'DnCNN depth=17 width=64 BatchNorm; no sigmoid','crop':'random 512x512 per image per epoch','lr_schedule':{'type':'MultiStepLR','milestones':[args.decay_epoch],'gamma':0.1}} ,indent=2))
    began=time.time()
    for ep in range(start,args.epochs):
      ds.set_epoch(ep); loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,pin_memory=True,drop_last=True); model.train(); losses=[]; mx=0
      for bi,c01 in enumerate(loader):
        x=(LOW+RANGE*c01.to(device,non_blocking=True)); y=legacy.observe(x,args.kind,params,stable_seed(args.seed,ep,bi,'y')); z,t=legacy.make_pair(y,args.kind,args.tau,params,stable_seed(args.seed,ep,bi,'pair'),args.quad_order); mx=max(mx,float(t.abs().max())); opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16): loss=F.mse_loss(model(z),t)
        if not torch.isfinite(loss): raise FloatingPointError('non-finite loss')
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); scaler.step(opt); scaler.update(); losses.append(float(loss.detach()))
      rec={'epoch':ep+1,'loss':float(np.mean(losses)),'target_abs_max':mx,'elapsed_seconds':time.time()-began}; history.append(rec); print(json.dumps({'event':'epoch',**rec}),flush=True)
      scheduler.step(); torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'epoch':ep+1,'history':history},latest); (out/'history.json').write_text(json.dumps(history,indent=2))
    metrics=save_diag(model,legacy,params,args,device,out); (out/'diagnostic.json').write_text(json.dumps({'complete_epoch':args.epochs,'metrics':metrics},indent=2)); print(json.dumps({'event':'complete','metrics':metrics}),flush=True)
if __name__=='__main__': main()
