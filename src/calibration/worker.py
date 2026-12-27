"""Calibrate batch normalization layer by layer for each epoch-600 model."""
from prepare import *
import gc, math
import layerwise_bn as bn
import eval600 as ev, noise_models as nm
from train_candidates import DnCNN
from contextlib import contextmanager

def read(f):return json.loads(f.read_text())
def save(f,x):ev.write_json(f,x)
def mem(gib=8):
    for j in range(1440):
        free=torch.cuda.mem_get_info()[0]/2**30
        if free>=gib:return
        if j%12==0:log('WAIT free GiB',round(free,1))
        time.sleep(10)
    raise TimeoutError('waiting for device')
def init(k):
    if '_' in k:
        assert ev.J==5 and ev.digest(Path('eval600.py'))=='f16b854371e2eb6814778b2b5e11fc2d54698512e9db9fc7e2dccda9e22502d8'
        ev.ACTIVE_PARAMS=read(manifest(k))['params']
        return None
    sys.path.insert(0,str(getbase(k)))
    import train
    assert Path(train.__file__).resolve()==getbase(k)/'train.py'
    return train

def validation(d,m):
    images={}
    for i in range(801,901):
        x,y=[np.load(d/f'{i}{z}.npy',mmap_mode='r') for z in 'xy']
        assert [sha(memoryview(x)),sha(memoryview(y))]==m['validation'][str(i)]
        images[i]=(x,y)
    return images

def load_model(k,t,tr):
    cp,digest=weights(k,t)
    protocol=read(src(k)/t/'protocol.json')
    if tr:
        assert all(ev.digest(getbase(k)/n)==h for n,h in protocol['source'].items())
        assert protocol['effective_batch']==4 and protocol['epochs']==600
        model=tr.DnCNN()
        state=torch.load(cp,map_location='cpu',weights_only=True)
    else:
        assert protocol['group']==k and protocol['tau']==(None if t=='supervised' else int(t[3:])/100)
        assert protocol['noise_parameters']==ev.ACTIVE_PARAMS
        assert all(ev.digest(Path(n))==h for n,h in protocol['source_sha256'].items())
        model=DnCNN()
        r=torch.load(cp,map_location='cpu',weights_only=True)
        assert r['epoch']==600
        state=r['model']
    model.load_state_dict(state)
    return model.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last),digest

def inputs(k,t,tr,d,m):
    y=np.load(d/'train.npy',mmap_mode='r')
    assert sha(memoryview(y))==m['crops'] and y.shape==(800,512,512,3)
    if k=='gaussian':
        assert m['crops']=='7414e4d8d3596d31c8add9957349828b4c75371c4cc18dfbe4811db9e1213239'
    out=torch.empty(y.shape,device='cuda')
    if t in ['sup','supervised']:
        for j in range(0,800,16):out[j:j+16].copy_(torch.from_numpy(y[j:j+16].copy()))
        return out.permute(0,3,1,2),m['crops']
    kind=k.split('_')[0]
    a=int(t[1:] if tr else t[3:])/100
    digest=hashlib.sha256()
    for j,i in enumerate(m['ids']):
        obs=torch.from_numpy(y[j].copy()).cuda().permute(2,0,1).unsqueeze(0)
        seed=nm.stable_seed(42171,'population-bn-aux-v1',kind,i,0)
        torch.cuda.manual_seed(seed)
        if tr:z=tr.pair(obs,k,a)[0]
        else:
            nm.seed_all(seed)
            z=obs+(a*torch.randn_like(obs) if kind=='pg' else a/math.sqrt(3)*nm.student_t3_like(obs))
        out[j].copy_(z[0].permute(1,2,0))
        digest.update(memoryview(out[j].cpu().numpy()))
    assert torch.isfinite(out.amax())
    return out.permute(0,3,1,2),digest.hexdigest()
def check(old,new):
    after=new.state_dict()
    for key,v in old.state_dict().items():
        if not key.endswith(('running_mean','running_var')):assert torch.equal(v,after[key]),key
    assert all(bool(torch.isfinite(v).all()) for v in after.values())

@torch.no_grad()
def calibrated(k,t,tr,d,m,path):
    orig,h=load_model(k,t,tr)
    meta=dict(group=k,tag=t,source_sha256=h,epoch=600,manifest=m['manifest'],crop_sha256=m['crops'],
              crop_seed=42171,images=800,aux_draws=0 if t in ['sup','supervised'] else 1,
              aux_seed_rule='stable_seed(42171,population-bn-aux-v1,kind,id,0)',batch=4,
              torch=str(torch.__version__),tf32=False,crop=512,layerwise=ev.digest(O/'layerwise_bn.py'),
              worker=ev.digest(Path(__file__)),prep=ev.digest(O/'prepare.py'))
    ck=path/'calibrated.pt'
    if ck.exists():
        r=torch.load(ck,map_location='cpu',weights_only=True)
        assert r['meta']==meta
        import copy
        new=copy.deepcopy(orig)
        new.load_state_dict(r['model'])
        check(orig,new)
        log(k,t,'BN restored')
    else:
        log(k,t,'BN begin')
        z,zh=inputs(k,t,tr,d,m)
        start=time.monotonic()
        new,stats=bn.calibrate(orig,z,4,lambda j,r:log(k,t,'BN',j,round(time.monotonic()-start,1)))
        del z
        assert len(stats)==15 and all(q['n']==800*512*512 for q in stats)
        check(orig,new)
        r=dict(meta=meta,stats=stats,input_sha256=zh,model={n:v.cpu() for n,v in new.state_dict().items()})
        tmp=path/'calibrated.tmp'
        torch.save(r,tmp)
        os.replace(tmp,ck)
        log(k,t,'BN saved')
    save(path/'bn.json',dict(meta=meta,stats=r['stats'],input_sha256=r['input_sha256'],sha256=ev.digest(ck)))
    return new

@torch.inference_mode()
def evaluate(k,t,tr,images,path,model):
    code=ev.digest(path/'calibrated.pt')
    f=path/'partial.json'
    if tr:
        alpha=None if t=='sup' else int(t[1:])/100
        means,rows=tr.evaluate(model,k,alpha,images,True)
        assert [r['image'] for r in rows]==list(range(801,901))
        draws=tr.cfg[k][-1] if alpha else 1
    else:
        kind=k.split('_')[0]
        pct=None if t=='supervised' else int(t[3:])
        draws=1 if pct is None else 5
        state=read(f) if f.exists() else dict(weights=code,rows=[])
        assert state['weights']==code
        rows=state['rows']
        for i in range(801+len(rows),901):
            xx,yy=images[i]
            y=torch.from_numpy(yy.copy()).cuda().permute(2,0,1).unsqueeze(0).contiguous()
            if pct is None:pred=ev.tiled(model,y)
            else:pred,q=ev.restore_mc(model,y,i,kind,pct,nm,True)
            x=torch.from_numpy(xx.copy()).float().div_(255).cuda().permute(2,0,1).unsqueeze(0).contiguous()
            mse=(pred-x).square().mean(dtype=torch.float64).item()
            row=dict(image=i,MSE=mse,PSNR=-10*math.log10(max(mse,1e-15)),SSIM=nm.image_ssim(x,pred))
            if pct is not None:row['Q']=q
            row.update({'clipped_'+n:v for n,v in ev.metrics(pred,x,nm).items()})
            assert all(math.isfinite(v) for v in row.values())
            rows.append(row)
            if i%5==0 or i==801:
                save(f,state)
                log(k,t,'eval',len(rows))
        assert [r['image'] for r in rows]==list(range(801,901))
        means={n:math.fsum(x[n] for x in rows)/100 for n in rows[0] if n!='image'}
    assert ('Q' in means)==(t not in ['sup','supervised'])
    save(path/'result.json',dict(group=k,tag=t,weights=code,metrics=means,rows=rows,draws=draws,clip=False))
    log(k,t,'DONE',means)

def summarize(k):
    ts=tags(k)
    docs={t:read(O/k/t/'result.json') for t in ts if (O/k/t/'result.json').exists()}
    if len(docs)!=len(ts):return
    assert all(len(r['rows'])==100 and r['group']==k and r['tag']==t for t,r in docs.items())
    metrics={t:r['metrics'] for t,r in docs.items()}
    candidates=ts[1:]
    selected=min(candidates,key=lambda t:metrics[t]['Q'])
    save(O/k/'summary.json',dict(group=k,Q_selected=selected,lowest_MSE=min(candidates,key=lambda t:metrics[t]['MSE']),
        highest_PSNR=max(candidates,key=lambda t:metrics[t]['PSNR']),results=metrics))
    log('GROUP DONE',k,selected)

def main(k):
    assert __debug__ and torch.cuda.device_count()==1
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.35)
    tr=init(k)
    d=cache/k
    m=read(d/'ready.json')
    assert m['manifest']==sha(manifest(k).read_bytes()) and sorted(m['ids'])==list(range(1,801))
    dest=O/k
    dest.mkdir(exist_ok=True)
    if not (dest/'crops.json').exists():save(dest/'crops.json',m)
    assert read(dest/'crops.json')==m
    images=None
    for t in tags(k):
        if len(sys.argv)>2 and t!=sys.argv[2]:continue
        path=dest/t
        path.mkdir(exist_ok=True)
        with (path/'job.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if (path/'result.json').exists():continue
            mem()
            model=calibrated(k,t,tr,d,m,path)
            gc.collect()
            torch.cuda.empty_cache()
            if images is None:images=validation(d,m)
            evaluate(k,t,tr,images,path,model)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    with (dest/'summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        summarize(k)
if __name__=='__main__':main(sys.argv[1])
