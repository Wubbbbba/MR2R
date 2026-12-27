"""Three-stage single-noise experiment."""
import argparse, hashlib, fcntl, json, math, os, sys, time
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
root=Path(__file__).resolve().parent
original=root.parent
sys.path.insert(0,str(original))
import train as legacy
from cache import cache
from train import batch, pair, DnCNN, emit, persist, evaluate, queues

BATCH_SIZE=4
EPOCHS=600
schedule=[[1,.001],[201,.0001],[331,.00001]]
def rate(epoch):
    assert 1<=epoch<=600
    return next(lr for first,lr in reversed(schedule) if epoch>=first)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(k):
    # Evaluation uses only the draw count from legacy.cfg.
    assert Path(legacy.__file__).resolve()==original/'train.py'
    codes=[digest(original/f) for f in ('train.py','cache.py')]
    if k=='gaussian':
        assert codes==['6295f246b44d2af6f6de28588dbf1e55185bcbc8f3ce2e4e890f0d82f6004fb7',
                       'c36fa4cb501a2442d11caed2d55a8993365e8f82497641227cda2212ffdee719']
    else:
        assert codes==['264d7fed6803b2924d41f4fe2fcaeadb79df626472723ed41a43291f96295160',
                       'df26584600b201b387e83a9f6d742b52f5f333b4cd0af29e21930fe6c3e9f838']
    assert [rate(e) for e in (1,200,201,330,331,600)]==[.001,.001,.0001,.0001,.00001,.00001]

def make_scaler():
    return torch.amp.GradScaler('cuda') if hasattr(torch.amp,'GradScaler') else torch.cuda.amp.GradScaler()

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
        clean_selected=min(c,key=lambda t:records[t]['MSE']),highest_PSNR=max(c,key=lambda t:records[t]['PSNR']),results=records))

def run(k,tag,images,data_id,check=False):
    folder=root/k/tag
    E,b,J=EPOCHS,BATCH_SIZE,legacy.cfg[k][-1]
    a=None if tag=='sup' else int(tag[1:])/100
    info=dict(noise=k,tag=tag,alpha=a,seed=0,epochs=E,lr=schedule,
              microbatch=b,accumulate=1,effective_batch=b,train=800,validation=100,
              net='DnCNN17 RGB width64',crop=512,
              data_sha256=data_id,torch=str(torch.__version__),draws=J if a else 1,clip=False,
              optimizer='Adam',amp='fp16',validation_precision='fp32',train_crop='random',val_crop='center',
              source={n:digest(original/n) for n in ['train.py','cache.py']})
    if k=='gaussian':info['sigma']=.1
    else:info['scale']=.5 if k=='poisson' else 5
    info.update(initialization='fresh_seed_0',continuous_adam=True,
                evaluation_epochs=[600],driver=digest(Path(__file__)))
    if check:
        assert E==600 and info['lr']==schedule and b==4 and info['train']//b==200
        print(k,tag,'fresh',b,info['accumulate'],info['draws'],info['evaluation_epochs'])
        return
    folder.mkdir(exist_ok=True)
    lock=open(folder/'model.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=folder/'protocol.json'
    if protocol.exists(): assert json.loads(protocol.read_text())==info,'protocol changed'
    else:persist(protocol,info)
    if (folder/'final.json').exists():
        assert (folder/f'weights_{E:03d}.pt').exists()
        emit(event='already_done',tag=tag);return
    torch.manual_seed(0)
    model=DnCNN().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    scaler=make_scaler()
    ck=folder/'checkpoint_latest.pt'
    done=0
    if ck.exists():
        r=torch.load(ck,map_location='cpu',weights_only=True)
        assert r['protocol']==info
        done=r['epoch']; model.load_state_dict(r['model'])
        opt.load_state_dict(r['optimizer']); scaler.load_state_dict(r['scaler'])
        del r
    else:
        assert not list(folder.glob('epoch*.json')),'missing checkpoint'
        assert not list(folder.glob('*.pt')), 'unexpected checkpoint'
    emit(event='start',tag=tag,noise=k,completed=done,alpha=a,epochs=E,batch=b,accumulation=1)
    def validate(epoch):
        if epoch!=600:return
        report=folder/f'val_{epoch:03d}.json'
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
        lr=rate(epoch)
        for g in opt.param_groups:g['lr']=lr
        rng=np.random.default_rng(122600+epoch)
        indices=rng.permutation(np.arange(1,801)).reshape(-1,b)
        assert indices.shape==(200,4)
        torch.cuda.manual_seed(887000+epoch)
        total=0.; skipped=0
        for step,idx in enumerate(indices):
            opt.zero_grad(set_to_none=True)
            y,x=batch(images,idx,a is None,rng)
            z,t=pair(y,k,a) if a else (y,x)
            with torch.autocast('cuda',dtype=torch.float16):
                loss=F.mse_loss(model(z),t)
            loss_value=float(loss.detach())
            if not math.isfinite(loss_value): raise FloatingPointError(f'{tag} epoch={epoch} step={step}')
            scaler.scale(loss).backward()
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
        if epoch%10==0:
            backup=folder/f'checkpoint_{epoch:03d}.pt'
            if not backup.exists():
                import shutil
                tmp=backup.with_suffix('.tmp')
                shutil.copyfile(ck,tmp)
                os.replace(tmp,backup)
        persist(folder/f'epoch_{epoch:03d}.json',log)
        emit(event='epoch',**log)
        validate(epoch)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=list(queues));p.add_argument('slot',type=int,choices=[0,1])
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    k,s=args.kind,args.slot
    verify(k)
    if args.check:
        data_id=digest(original/k/'observations.json')
        for tag in sum(queues[k],[]):run(k,tag,None,data_id,True)
        return
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(s) and torch.cuda.device_count()==1
    d=cache(k)
    assert (d/'done').read_bytes()==(original/k/'observations.json').read_bytes()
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
