import argparse, hashlib, fcntl, json, math, os, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cache import root, cache
from pathlib import Path

queues={'poisson':[['a015','a012','a030'],['sup','a020','a050']],
        'gamma':[['a020','a012','a030'],['sup','a015','a050']]}
# (epochs, first reduced epoch, batch, accumulation steps, inference draws)
cfg={'poisson':(300,241,2,25,5),'gamma':(400,321,4,5,10)}

def emit(**d):
    print(json.dumps(dict(time=time.strftime('%FT%T%z'),**d),allow_nan=False),flush=True)

def persist(p,item):
    tmp=p.with_name(p.name+'.tmp')
    if p.suffix=='.pt':
        torch.save(item,tmp)
    else:
        tmp.write_text(json.dumps(item,allow_nan=False,indent=1))
    os.replace(tmp,p)

class DnCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[nn.Conv2d(3,64,3,padding=1),nn.ReLU(True)]
        for _ in range(15):
            layers += [nn.Conv2d(64,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(True)]
        self.body=nn.Sequential(*layers,nn.Conv2d(64,3,3,padding=1))
    def forward(self,x):
        return x-self.body(x)

def pair(y,k,a):
    if k=='poisson':
        n=y*2.
        t=torch.binomial(n,torch.full_like(n,a))
        return (.5/(1-a))*(n-t),(.5/a)*t
    u=torch._standard_gamma(torch.full_like(y,5*a))
    v=torch._standard_gamma(torch.full_like(y,5*(1-a)))
    s=u/(u+v).clamp_min(1e-30)
    return y*(1-s)/(1-a),y*s/a

def batch(images,idx,sup,rng=None):
    ys=[]; xs=[]
    for i in idx:
        x,y=images[int(i)]
        if rng is None: rect=np.s_[:,:]
        else:
            h,w=y.shape[:2]
            r,c=rng.integers(0,h-511),rng.integers(0,w-511)
            rect=np.s_[r:r+512,c:c+512]
        ys.append(y[rect])
        if sup: xs.append(x[rect])
    def to_gpu(arr): return torch.from_numpy(np.stack(arr)).cuda().permute(0,3,1,2)
    return to_gpu(ys),to_gpu(xs).float()/255 if sup else None

def ssim(x,p):
    t=torch.arange(-5,6,device=x.device,dtype=x.dtype)
    g=torch.softmax(-t.square()/4.5,0)
    w=torch.outer(g,g).expand(3,1,-1,-1).contiguous()
    def avg(a):return F.conv2d(F.pad(a,(5,)*4,mode='reflect'),w,groups=3)
    u,v=avg(x),avg(p)
    num=(2*u*v+1e-4)*(2*(avg(x*p)-u*v)+9e-4)
    den=(u.square()+v.square()+1e-4)*(avg(x*x)+avg(p*p)-u.square()-v.square()+9e-4)
    return (num/den).mean((1,2,3))

@torch.inference_mode()
def evaluate(m,k,a,images,final):
    m.eval()
    draws=cfg[k][-1] if a else 1
    torch.cuda.manual_seed(514902)
    rows=[]
    for start in range(801,901,4):
        y,x=batch(images,range(start,start+4),True)
        total=0.; cross=0.
        for _ in range(draws):
            if a: z,t=pair(y,k,a)
            else: z=y
            p=m(z)
            total=total+p
            if a: cross=cross+(p*t).mean((1,2,3),dtype=torch.float64)
        pred=total/draws
        mse=(pred-x).square().mean((1,2,3),dtype=torch.float64)
        vals={'MSE':mse,'PSNR':-10*torch.log10(mse)}
        if a:vals['Q']=pred.square().mean((1,2,3),dtype=torch.float64)-2*cross/draws
        if final:
            vals['SSIM']=ssim(x,pred)
            vals['input_PSNR']=-10*torch.log10((x-y).square().mean((1,2,3)))
        z=torch.stack(list(vals.values()),1).cpu().tolist()
        for i,r in enumerate(z): rows.append(dict(image=start+i,**dict(zip(vals,r))))
    summary={key:sum(r[key] for r in rows)/100 for key in vals}
    return summary,rows

def finish(k):
    path=root/k
    records={}
    for tag in sorted(sum(queues[k],[])):
        f=path/tag/'final.json'
        if not f.exists():return
        records[tag]=json.loads(f.read_text())['metrics']
    c=[t for t in records if t!='sup']
    q=min(c,key=lambda t:records[t]['Q'])
    persist(path/'summary.json',dict(fixed=queues[k][0][0],Q_selected=q,
        clean_selected=min(c,key=lambda t:records[t]['MSE']),results=records))

def run(k,tag,images,data_id):
    folder=root/k/tag
    folder.mkdir(exist_ok=True)
    lock=open(folder/'model.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    E,drop,b,acc,J=cfg[k]
    a=None if tag=='sup' else int(tag[1:])/100
    info=dict(noise=k,tag=tag,alpha=a,seed=0,epochs=E,lr=[[1,.001],[drop,.0001]],
              microbatch=b,accumulate=acc,effective_batch=b*acc,train=800,validation=100,
              scale=.5 if k=='poisson' else 5,net='DnCNN17 RGB width64',crop=512,
              data_sha256=data_id,torch=str(torch.__version__),draws=J if a else 1,clip=False,
              optimizer='Adam',amp='fp16',validation_precision='fp32',train_crop='random',val_crop='center',
              source={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['train.py','cache.py']})
    protocol=folder/'protocol.json'
    if protocol.exists(): assert json.loads(protocol.read_text())==info,'protocol changed'
    else:persist(protocol,info)
    if (folder/'final.json').exists():
        assert (folder/f'weights_{E:03d}.pt').exists()
        emit(event='already_done',tag=tag);return
    torch.manual_seed(0)
    model=DnCNN().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    scaler=torch.cuda.amp.GradScaler()
    ck=folder/'checkpoint_latest.pt'
    done=0
    if ck.exists():
        r=torch.load(ck,map_location='cpu',weights_only=True)
        assert r['protocol']==info
        done=r['epoch']; model.load_state_dict(r['model'])
        opt.load_state_dict(r['optimizer']); scaler.load_state_dict(r['scaler'])
        del r
    else: assert not list(folder.glob('epoch*.json')),'missing checkpoint'
    emit(event='start',tag=tag,noise=k,completed=done,alpha=a,epochs=E,batch=b,accumulation=acc)
    def validate(epoch):
        if epoch%10:return
        report=folder/f'val_{epoch:03d}.json'
        if report.exists() and epoch!=E:return
        weights=folder/f'weights_{epoch:03d}.pt'
        if not weights.exists():persist(weights,model.state_dict())
        start=time.monotonic()
        metrics,rows=evaluate(model,k,a,images,epoch==E)
        res=dict(epoch=epoch,tag=tag,metrics=metrics,seconds=time.monotonic()-start)
        emit(event='validation',**res)
        persist(report,res)
        if epoch==E:persist(folder/'final.json',dict(**res,per_image=rows,
            weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest()))
    if done: validate(done)

    for epoch in range(done+1,E+1):
        start=time.monotonic()
        model.train()
        lr=.001 if epoch<drop else .0001
        for g in opt.param_groups:g['lr']=lr
        rng=np.random.default_rng(122600+epoch)
        indices=rng.permutation(np.arange(1,801)).reshape(-1,acc,b)
        torch.cuda.manual_seed(887000+epoch)
        total=0.; skipped=0
        for step,idx in enumerate(indices):
            opt.zero_grad(set_to_none=True)
            loss_sum=0.
            for group in idx:
                y,x=batch(images,group,a is None,rng)
                z,t=pair(y,k,a) if a else (y,x)
                with torch.autocast('cuda',dtype=torch.float16):
                    loss=F.mse_loss(model(z),t)/acc
                scaler.scale(loss).backward()
                loss_sum=loss_sum+loss.detach()
            loss_value=float(loss_sum)
            if not math.isfinite(loss_value): raise FloatingPointError(f'{tag} epoch={epoch} step={step}')
            total+=loss_value
            scale=scaler.get_scale()
            scaler.step(opt);scaler.update()
            if scaler.get_scale()<scale:skipped+=1
            if epoch==done+1 and step in [0,3,7]:
                emit(tag=tag,event='progress',epoch=epoch,step=step+1,of=len(indices),loss=loss_value,seconds=round(time.monotonic()-start,2),peak_MB=round(torch.cuda.max_memory_allocated()/2**20))
        if skipped==len(indices): raise RuntimeError('no valid updates')
        torch.cuda.synchronize()
        log=dict(epoch=epoch,tag=tag,lr=lr,loss=total/len(indices),updates=len(indices)-skipped,
                 amp_skips=skipped,seconds=round(time.monotonic()-start,3),
                 peak_MB=round(torch.cuda.max_memory_allocated()/2**20))
        persist(ck,dict(epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
            scaler=scaler.state_dict(),protocol=info,metrics=log))
        persist(folder/f'epoch_{epoch:03d}.json',log)
        emit(event='epoch',**log)
        validate(epoch)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=list(queues));p.add_argument('slot',type=int,choices=[0,1])
    args=p.parse_args()
    k,s=args.kind,args.slot
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(s) and torch.cuda.device_count()==1
    d=cache(k)
    assert (d/'done').read_bytes()==(root/k/'observations.json').read_bytes()
    data_id=hashlib.sha256((d/'done').read_bytes()).hexdigest()
    info=json.loads((d/'done').read_text())
    images={}
    for i in range(1,901):
        x,y=[np.load(d/f'{i}{part}.npy',mmap_mode='r',allow_pickle=False) for part in 'xy']
        assert x.dtype==np.uint8 and y.dtype==np.float32 and x.shape==y.shape and list(y.shape)==info[str(i)][0]
        images[i]=(x,y)
    emit(event='queue',k=k,models=queues[k][s],gpu=s,data=data_id,pid=os.getpid())
    for tag in queues[k][s]:
        run(k,tag,images,data_id)
        torch.cuda.empty_cache()
    with open(root/k/'finish.lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        finish(k)
    emit(event='done',k=k,slot=s)
if __name__=='__main__':main()
