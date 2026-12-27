"""Evaluate Noise2Self checkpoints at epoch 600 using 25 disjoint masks."""
from pathlib import Path
import hashlib, json, math, os, sys, time
BASE = Path(__file__).resolve().parent
key,mode,action = sys.argv[1:]
assert key in ('pg_quarter','pg_base','gg_base','gg_quarter','gp_base')
assert mode=='masked' and action in ('verify','evaluate')
ROOT = BASE.parent / ('noise2self_gg' if key.startswith('gg_') else 'noise2self_pg_gp')
OUT = BASE / key / mode
OUT.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(ROOT))
from run import exclusive
import torch
import numpy as np
from PIL import Image
from observations import REGISTRY, verify_manifest, seed_for, params
from formal import DnCNN, tiled, draw, stable_seed, write_json
from methods import masked_prediction
from experiment import read_state, digest, score, protocol


src = ROOT/'results'/key/'noise2self'
rawfile = src/'checkpoint_e600.pt'
bnfile = src/'calibrated.pt'
oldfile = src/'direct.json'
fixed = ROOT.parent/'mixed_noise'/'training'/'runs'/key/'fixed_y.json'
if key.startswith('gg_'):fixed=ROOT/(key+'.json')
data = ROOT.parent/'data'/'DIV2K'/'validation_HR_full'
methods=['calibrated_direct','original_masked25']
def report(*args):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*args,flush=True)

def verify():
    cfg=protocol(key,'noise2self')
    assert cfg['torch']==REGISTRY[key]['torch']
    orig=read_state(rawfile,cfg)
    assert orig['epoch']==600
    bn=torch.load(bnfile,map_location='cpu',weights_only=True)
    direct=json.loads(oldfile.read_bytes())
    assert direct['identity']==dict(protocol=cfg,weights_sha256=digest(rawfile),bn_sha256=digest(bnfile),epoch=600,inference='direct')
    assert [u['image_id'] for u in direct['rows']]==list(range(801,901))
    assert bn['meta']['source']==digest(rawfile) and bn['meta']['config']==cfg and bn['meta']['input']=='Y'
    assert all(torch.equal(t,bn['model'][k]) for k,t in orig['model'].items() if not k.endswith(('running_mean','running_var')))
    xy=json.loads(fixed.read_bytes())
    assert xy['key']==key and xy['params']==params(key)
    fp=verify_manifest(key,xy['inputs'])
    assert fp==cfg['manifest']
    assert all((data/f'{i:04d}.png').is_file() for i in range(801,901))
    report('Verified epoch 600 checkpoint, BN statistics, validation IDs and observation manifest',fp)
    return orig['model'],bn['model'],direct,xy['inputs'][800:]

@torch.inference_mode()
def evaluate(verified):
    orig,bn,direct,records=verified
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    assert torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    models=[]
    for state in (orig,):
        m=DnCNN()
        m.load_state_dict(state,strict=True)
        models.append(m.cuda().eval())
    identity=dict(reference=direct['identity'],direct_sha256=digest(oldfile),script=digest(Path(__file__)),
                  mask_seed="stable_seed(0,'N2S-val',image_id)",mask_groups=25,metrics='full RGB / clip after inference / image mean')
    partial=OUT/'paired.partial.json'
    full=OUT/'paired.json'
    if full.exists():
        done=json.loads(full.read_bytes())
        assert done['identity']==identity and len(done['rows'])==100
        report('already complete')
        return
    rows=[]
    if partial.exists():
        saved=json.loads(partial.read_bytes())
        assert identity==saved['identity']
        rows=saved['rows']
        assert [r['image_id'] for r in rows]==list(range(801,801+len(rows)))
    report('started',torch.cuda.get_device_name(0),'starting at',len(rows)+1)
    def put(i,y,x):
        m=models[0]
        seed=stable_seed(0,'N2S-val',i)
        torch.cuda.synchronize()
        start=time.monotonic()
        pred=masked_prediction(lambda z:tiled(m,z),y,seed)
        torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        r=score(pred,x)
        assert all(math.isfinite(v) for v in r.values())
        return dict(**r,forward_seconds=elapsed)
    for i,seed,sha in records[len(rows):]:
        assert i==801+len(rows) and seed==seed_for(key,i)
        start=time.monotonic()
        with Image.open(data/f'{i:04d}.png') as im:
            clean=np.array(im.convert('RGB'),dtype=np.uint8)
        y=draw(torch.from_numpy(clean.astype(np.float32)/255.).cuda(),key.split('_')[0],seed,**params(key)).cpu().numpy()
        assert hashlib.sha256(memoryview(y)).hexdigest()==sha,('fixed Y mismatch',i)
        noisy=torch.from_numpy(y.transpose(2,0,1).copy()).unsqueeze(0).cuda()
        x=torch.from_numpy(clean.transpose(2,0,1).copy()).unsqueeze(0).cuda().float().div_(255.)
        old=direct['rows'][i-801]
        row=dict(image_id=i,y_sha256=sha,mask_seed=stable_seed(0,'N2S-val',i),
                 calibrated_direct={k:v for k,v in old.items() if k!='image_id'})
        row['original_masked25']=put(i,noisy,x)
        rows.append(row)
        write_json(partial,dict(identity=identity,rows=rows))
        report('paired',len(rows),'seconds',round(time.monotonic()-start,3),'means',*[round(math.fsum(v[m]['projected_psnr'] for v in rows)/len(rows),5) for m in methods])
    assert len(rows)==100
    means={m:{k:math.fsum(v[m][k] for v in rows)/len(rows) for k in rows[0][m]} for m in methods}
    assert means['calibrated_direct']==direct['mean']
    write_json(full,dict(identity=identity,rows=rows,means=means))
    report('completed',means)

if __name__=='__main__':
    assert __debug__
    with exclusive(OUT/'eval.lock'):
        verified=verify()
        if action=='evaluate':
            card=os.environ['CUDA_VISIBLE_DEVICES']
            assert card.isdigit()
            gpu='gpu-'+os.uname().nodename+'-'+card+'.lock'
            with exclusive(BASE.parent/'noise2self_pg_gp'/'locks'/gpu),exclusive(BASE.parent/'noise2self_gg'/'locks'/gpu),exclusive(ROOT/'locks'/(key+'.lock')):
                evaluate(verified)
