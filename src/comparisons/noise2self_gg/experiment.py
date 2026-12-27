"""Train and evaluate denoising baselines."""
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from formal import (DnCNN, image_ssim, tiled, stable_seed, atomic_write, write_json,
                    learning_rate, make_scaler)
from observations import ROOT, REGISTRY, params, NoisyCrops
from methods import objective, masked_prediction, METHODS


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def protocol(group, method):
    if method not in METHODS:
        raise ValueError(method)
    sources = ['experiment.py','formal.py','methods.py','observations.py','run.py','registry.json','layerwise_bn.py','calibration.py']
    return dict(group=group, method=method, manifest=REGISTRY[group]['manifest'],
                params=params(group), seed=0, architecture='DnCNN-17 RGB width64',
                model_seed=stable_seed(0,'fixed_y_model_init'), crop=512, train=800,
                validation=100, batch_size=4, accumulate=1, epochs=600,
                optimizer='Adam', grad_clip_norm=5., amp='fp16', scale=128.,
                lr=[[1,200,.001],[201,330,.0001],[331,600,.00001]],
                torch=str(torch.__version__), evaluation='E600 masked BN and original BN, 25 masks, core512 halo32',
                primary='projected_psnr', source={f:digest(ROOT/f) for f in sources},
                method_settings=({'mask_density':'1/25','mask':'RGB joint','replace':'iid U[0,1]'}
                    if method=='noise2self' else
                    {'neighbors':8,'lambda':'2*epoch/600','guide':'no gradient, no BN running update'}))


def event(**record):
    print(json.dumps(record,allow_nan=False),flush=True)


def backup(path,epoch):
    if epoch%10:
        return
    dst=path.parent / f'checkpoint_e{epoch:03d}.pt'
    if dst.exists():
        if digest(dst)!=digest(path):
            raise RuntimeError('Conflicting snapshot')
        return
    try:
        os.link(path,dst)  # latest is always replaced atomically
    except OSError:
        def copy(f):
            with path.open('rb') as src:
                shutil.copyfileobj(src,f)
        atomic_write(dst,copy)


def read_state(path,cfg):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['config']!=cfg:
        raise ValueError('Incompatible checkpoint protocol')
    epoch=state['epoch']
    if not 1<=epoch<=600 or [e['epoch'] for e in state['history']]!=list(range(1,epoch+1)):
        raise ValueError('Invalid checkpoint history')
    if any(e['updates']+e['amp_skips']!=200 for e in state['history']):
        raise ValueError('Unexpected batch count')
    steps={int(v['step']) for v in state['optimizer']['state'].values()}
    if steps!={sum(e['updates'] for e in state['history'])} or not state['scaler']:
        raise ValueError('Incomplete Adam or scaler state')
    return state


def train_step(model,batch,opt,scaler,cfg,epoch,index):
    if set(batch)!={'id','y'} or tuple(batch['y'].shape)!=(4,3,512,512):
        raise ValueError('Unexpected data in self-supervised batch')
    y=batch['y'].cuda(non_blocking=True)
    seed=stable_seed(0,'baseline',cfg['method'],cfg['group'],epoch,index)
    opt.zero_grad(set_to_none=True)
    gp=cfg['group'].startswith('gp_')
    saved=[buf.clone() for buf in model.buffers()] if gp else []
    loss=objective(model,cfg['method'],y,seed,epoch)
    retry=False
    if not torch.isfinite(loss).item() and gp:
        with torch.no_grad():
            for buf,value in zip(model.buffers(),saved):
                buf.copy_(value)
        del loss
        retry=True
        loss=objective(model,cfg['method'],y,seed,epoch,amp=False)
        event(event='fp32_retry',epoch=epoch,batch=index,seed=seed)
    value=loss.item()
    if not math.isfinite(value):
        raise FloatingPointError(f'Nonfinite loss at {epoch}/{index}')
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.).item()
    if not math.isfinite(norm):
        scale=scaler.get_scale()
        if scale<=1e-5:
            raise FloatingPointError('Minimum loss scale')
        scaler.update(new_scale=scale*.5)
        event(event='amp_skip',epoch=epoch,batch=index,new_scale=scale*.5)
        return value,True,retry
    scaler.step(opt)
    scaler.update()
    return value,False,retry


def fit(ys,folder,cfg):
    folder.mkdir(parents=True,exist_ok=True)
    protocol_path=folder/'protocol.json'
    latest=folder/'checkpoint_latest.pt'
    if protocol_path.exists():
        if json.loads(protocol_path.read_bytes())!=cfg:
            raise ValueError('Existing run has a different protocol')
    elif any(folder.iterdir()):
        raise RuntimeError('Unidentified run files')
    else:
        write_json(protocol_path,cfg)
    if not latest.exists() and any(f!=protocol_path for f in folder.iterdir()):
        raise RuntimeError('Missing latest checkpoint. No automatic restart.')
    ds=NoisyCrops(ys,cfg['group'])
    torch.manual_seed(cfg['model_seed'])
    torch.cuda.manual_seed_all(cfg['model_seed'])
    model=DnCNN().cuda()
    opt=torch.optim.Adam(model.parameters(),lr=learning_rate(1))
    scaler=make_scaler()
    history=[]
    if latest.exists():
        state=read_state(latest,cfg)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        history=state['history']
        backup(latest,state['epoch'])
        write_json(folder/'history.json',history)
        del state
    event(event='ready',group=cfg['group'],method=cfg['method'],completed=len(history))
    model.train()
    for epoch in range(len(history)+1,601):
        ds.epoch=epoch
        gen=torch.Generator().manual_seed(stable_seed(0,'fixed_y_order',epoch))
        loader=DataLoader(ds,batch_size=4,shuffle=True,generator=gen,num_workers=0,pin_memory=True)
        lr=learning_rate(epoch)
        for group in opt.param_groups:
            group['lr']=lr
        started=time.monotonic()
        skips=retries=0
        total=0.
        seen=[]
        for index,batch in enumerate(loader):
            seen.extend(batch['id'].tolist())
            loss,skip,retry=train_step(model,batch,opt,scaler,cfg,epoch,index)
            total+=loss
            skips+=int(skip)
            retries+=int(retry)
        if len(loader)!=200 or sorted(seen)!=list(range(1,801)) or skips==200:
            raise RuntimeError('Invalid epoch')
        if not all(torch.isfinite(b).all().item() for b in model.state_dict().values()):
            raise FloatingPointError('Invalid model or BatchNorm buffers')
        row=dict(epoch=epoch,lr=lr,loss=total/200,updates=200-skips,
                 amp_skips=skips,fp32_retries=retries,seconds=round(time.monotonic()-started,3))
        history.append(row)
        state=dict(epoch=epoch,config=cfg,model=model.state_dict(),optimizer=opt.state_dict(),
                   scaler=scaler.state_dict(),history=history)
        atomic_write(latest,lambda f:torch.save(state,f))
        backup(latest,epoch)
        write_json(folder/'history.json',history)
        event(event='epoch',group=cfg['group'],method=cfg['method'],**row)


def score(pred,x):
    output=pred.clamp(0,1)
    if not torch.isfinite(pred).all().item():
        raise FloatingPointError('Nonfinite raw prediction')
    result={'projected_ssim':image_ssim(x,output)}
    for label,v in [('raw',pred),('projected',output)]:
        mse=(v-x).square().mean(dtype=torch.float64).item()
        result[label+'_mse']=mse
        result[label+'_psnr']=-10*math.log10(max(mse,1e-15))
    return result


@torch.inference_mode()
def evaluate(val, folder, cfg, prepared):
    from calibration import recalibrate

    ck = folder / 'checkpoint_e600.pt'
    state = read_state(ck, cfg)
    if state['epoch'] != 600:
        raise ValueError('Expected epoch 600')
    original = DnCNN()
    original.load_state_dict(state['model'], strict=True)
    original.cuda().eval().requires_grad_(False)
    source = digest(ck)
    calibrated = recalibrate(original, prepared, folder, cfg, source)
    bn_digest = digest(folder / 'masked_bn.pt')
    for label, model, bn in [('masked_bn25', calibrated, bn_digest),
                             ('original_masked25', original, source)]:
        identity = dict(protocol=cfg, weights_sha256=source, bn_sha256=bn,
                        epoch=600, inference=label, mask_groups=25)
        evaluate_masks(model, val, folder, identity)


def evaluate_masks(model, val, folder, identity):
    label = identity['inference']
    group = identity['protocol']['group']
    report = folder / (label + '.json')
    partial = folder / (label + '.partial.json')
    rows = []
    cached = report if report.exists() else partial
    if cached.exists():
        saved = json.loads(cached.read_bytes())
        rows = saved['rows']
        if (saved['identity'] != identity or len(rows) > 100 or
                [r['image_id'] for r in rows] != list(range(801, 801+len(rows)))):
            raise ValueError('Mismatched evaluation')
        if report.exists() and len(rows) == 100:
            event(event='complete', group=group, mode=label, **saved['mean'])
            return
    for i, y, path in val[len(rows):]:
        if i != 801 + len(rows):
            raise ValueError('Incorrect validation order')
        noisy = torch.from_numpy(y.transpose(2, 0, 1).copy()).unsqueeze(0).cuda()
        seed = stable_seed(0, 'N2S-val', i)
        torch.cuda.synchronize()
        start = time.monotonic()
        pred = masked_prediction(lambda z: tiled(model, z), noisy, seed)
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        with Image.open(path) as im:
            x = np.array(im.convert('RGB'), dtype=np.uint8)
        clean = torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).cuda().float().div_(255.)
        rows.append(dict(image_id=i, mask_seed=seed, forward_seconds=seconds, **score(pred, clean)))
        if len(rows) % 5 == 0:
            write_json(partial, dict(identity=identity, rows=rows))
            event(event='eval', mode=label, images=len(rows))
    if len(rows) != 100:
        raise ValueError('Expected 100 validation images')
    fields = ('raw_mse', 'raw_psnr', 'projected_mse', 'projected_psnr', 'projected_ssim', 'forward_seconds')
    mean = {k: math.fsum(r[k] for r in rows) / len(rows) for k in fields}
    write_json(report, dict(identity=identity, rows=rows, mean=mean))
    partial.unlink(missing_ok=True)
    event(event='complete', group=group, mode=label, **mean)
