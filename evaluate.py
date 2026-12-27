"""J=30 replay on the public checkpoint layout. One process and one visible CUDA device."""
import argparse, csv, hashlib, json, math, statistics, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parent
def sha(x): return hashlib.sha256(x).hexdigest()
def read_image(folder,i,crop):
    with Image.open(folder/f"{i:04d}.png") as im:
        if crop:
            l,t=round((im.width-512)/2),round((im.height-512)/2)
            im=im.crop((l,t,l+512,t+512))
        return np.array(im.convert("RGB"),dtype=np.uint8)

# Single-noise sampling follows the exact draw order of the experiment.
def inputs(k,base,manifest):
 f=base/k/'observations.json'
 assert sha(f.read_bytes())==manifest
 m=json.loads(f.read_bytes())
 out={}
 for i,x in clean.items():
  shape,seed,hx,hy=m[str(i)]
  assert list(x.shape)==shape and sha(memoryview(x))==hx,(i,'X')
  torch.cuda.manual_seed(seed)
  a=torch.from_numpy(x).cuda().float()/255
  if k=='gaussian':y=a+.1*torch.randn_like(a)
  elif k=='gamma':y=torch._standard_gamma(torch.full_like(a,5.))*a/5
  else:y=torch.poisson(a*2)*.5
  y=y.cpu().numpy()
  assert sha(memoryview(y))==hy,(i,'Y')
  out[i]=x,y
 return out
@torch.inference_mode()
def evalone(tr,model,k,t,images):
 a=int(t[1:])/100
 n0=tr.cfg[k][-1]
 assert n0==(10 if k=='gamma' else 5)
 rows={j:[] for j in sorted(set((n0,10,20,30)))}
 torch.cuda.manual_seed(514903)
 extra=torch.cuda.get_rng_state()
 torch.cuda.manual_seed(514902)
 for i in range(801,901,4):
  y,x=tr.batch(images,range(i,i+4),True)
  total=0.;cross=0.
  for j in range(1,31):
   if j==n0+1:
    old=torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(extra)
   z,target=tr.pair(y,k,a)
   p=model(z)
   total=total+p
   cross=cross+(p*target).mean((1,2,3),dtype=torch.float64)
   if j not in rows:continue
   v=total/j
   vals={'Q':v.square().mean((1,2,3),dtype=torch.float64)-2*cross/j}
   for u,keys in [(v,('MSE','PSNR','SSIM')),(v.clamp(0,1),('clipped_mse','clipped_psnr_db','clipped_ssim'))]:
    m=(u-x).square().mean((1,2,3),dtype=torch.float64)
    vals[keys[0]]=m;vals[keys[1]]=-10*torch.log10(m);vals[keys[2]]=tr.ssim(x,u)
   for b,scores in enumerate(torch.stack(list(vals.values()),1).cpu().tolist()):
    assert all(map(math.isfinite,scores))
    rows[j].append(dict(image=i+b,**dict(zip(vals,scores))))
  extra=torch.cuda.get_rng_state()
  torch.cuda.set_rng_state(old)
  if i in (801,849):print('PROGRESS',k,t,i+4-801,flush=True)
 return rows


@torch.inference_mode()
def single_supervised(tr,model,images):
    rows=[]
    for i in range(801,901,4):
        y,x=tr.batch(images,range(i,i+4),True)
        v=model(y)
        vals={}
        for u,keys in [(v,("MSE","PSNR","SSIM")),(v.clamp(0,1),("clipped_mse","clipped_psnr_db","clipped_ssim"))]:
            m=(u-x).square().mean((1,2,3),dtype=torch.float64)
            vals[keys[0]]=m
            vals[keys[1]]=-10*torch.log10(m)
            vals[keys[2]]=tr.ssim(x,u)
        for b in range(4):
            rows.append(dict(image=i+b,**{k:float(z[b]) for k,z in vals.items()}))
    return rows

@torch.inference_mode()
def mixed(folder, model, meta):
    import stage, eval600 as ev, noise_models as nm
    g,t=meta["group"],meta["tag"]
    kind=g.split("_")[0]
    f=ROOT/"manifests"/(g+".json")
    assert sha(f.read_bytes())==meta["manifest"]
    manifest=json.loads(f.read_bytes())
    params=manifest["params"]
    ev.ACTIVE_PARAMS=params
    for i in range(801,901):
        xx=read_image(folder,i,False)
        idx,seed,h=manifest["inputs"][i-1]
        yy=stage.draw(torch.from_numpy(xx.astype(np.float32)/255.).cuda(),kind,seed,**params).cpu().numpy()
        assert i==idx and sha(memoryview(yy))==h, (i,"Y hash mismatch")
        y=torch.from_numpy(yy.copy()).cuda().permute(2,0,1).unsqueeze(0).contiguous()
        row=dict(image=i)
        if t=="supervised":
            v=ev.tiled(model,y)
        else:
            total=torch.zeros_like(y)
            cross=0.
            for j in range(30):
                seed=nm.stable_seed(0,"fixed-y-val-aux",kind,i,j)
                z,target=nm.make_pair(y,kind,int(t[3:])/100,params,seed,24 if kind=="gg" else 8)
                pred=ev.tiled(model,z)
                total.add_(pred)
                cross+=(pred*target).mean(dtype=torch.float64)
                del z,target,pred
            v=total/30
            row["Q"]=float(v.square().mean(dtype=torch.float64)-2*cross/30)
        x=torch.from_numpy(xx).float().div_(255).cuda().permute(2,0,1).unsqueeze(0).contiguous()
        for u,keys in [(v,("MSE","PSNR","SSIM")),(v.clamp(0,1),("clipped_mse","clipped_psnr_db","clipped_ssim"))]:
            mse=float((u-x).square().mean(dtype=torch.float64))
            row.update(zip(keys,(mse,-10*math.log10(mse),float(nm.image_ssim(x,u)))))
        yield row
        if i%10==0:print(g,t,i-800,"/ 100",flush=True)

def main():
    global clean
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("models","validation","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--group",required=True)
    p.add_argument("--tag",required=True)
    p.add_argument("--new-run",action="store_true",help="Read GROUP/TAG/calibrated.pt under --models from an independent calibration")
    a=p.parse_args()
    if not __debug__ or torch.cuda.device_count()!=1:
        p.error("Enable assertions and expose one GPU via CUDA_VISIBLE_DEVICES")
    if a.output.exists():p.error("Choose a new CSV output path")
    g,t=a.group,a.tag
    with (ROOT/"MODEL_INDEX.csv").open() as f:
        row=next((r for r in csv.DictReader(f) if (g,t)==(r["group"],r["model"])),None)
    if not row:p.error("Unknown group and tag. See MODEL_INDEX.csv")
    path=a.models/g/t/"calibrated.pt" if a.new_run else a.models/row["calibrated"]
    if not a.new_run:assert sha(path.read_bytes())==row["calibrated_sha256"],path
    state=torch.load(path,map_location="cpu",weights_only=True)
    meta=state["meta"]
    assert (meta["group"],meta["tag"],meta["epoch"])==(g,t,600)
    if str(torch.__version__)!=meta["torch"]:print("Recorded torch version",meta["torch"],"checking all observation hashes")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    if "_" in g:
        base=ROOT/"src/mixed"/("gg" if g.startswith("gg") else "pggp")
        sys.path.insert(0,str(base))
        from train_candidates import DnCNN
        model=DnCNN()
    else:
        base=ROOT/"src/single"
        if g=="gaussian":base=base/"gaussian_run"
        sys.path.insert(0,str(base))
        import train as tr
        clean={i:read_image(a.validation,i,True) for i in range(801,901)}
        images=inputs(g,base,meta["manifest"])
        model=tr.DnCNN()
    model.load_state_dict(state["model"],strict=True)
    model.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    if "_" in g:rows=list(mixed(a.validation,model,meta))
    elif t=="sup":rows=single_supervised(tr,model,images)
    else:rows=evalone(tr,model,g,t,images)[30]
    assert len(rows)==100 and all(math.isfinite(v) for r in rows for v in r.values())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",newline="") as f:
        writer=csv.DictWriter(f,["group","model",*rows[0]])
        writer.writeheader()
        writer.writerows(dict(group=g,model=t,**r) for r in rows)
    for key in rows[0]:
        if key!="image":print(key,statistics.mean(r[key] for r in rows),"published",row[key])

if __name__=="__main__":main()
