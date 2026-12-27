"""Compare direct and masked Noise2Self inference with and without BN calibration on GP Level 1."""
from pathlib import Path
import hashlib, json, math, os, sys, time, subprocess, fcntl
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0,str(ROOT))
from run import exclusive
import torch
import numpy as np
from PIL import Image
from observations import REGISTRY, verify_manifest, seed_for, params
from formal import DnCNN, tiled, draw, stable_seed, write_json
from methods import masked_prediction
from experiment import read_state, digest, score, protocol

key = 'gp_quarter'
src = ROOT/'results'/key/'noise2self'
rawfile = src/'checkpoint_e600.pt'
bnfile = src/'calibrated.pt'
oldfile = src/'direct.json'
fixed = ROOT.parent/'mixed_noise'/'training'/'runs'/key/'fixed_y.json'
data = ROOT.parent/'data'/'DIV2K'/'validation_HR_full'
methods = ['original_direct','calibrated_direct','original_masked25','calibrated_masked25']
def report(*args):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*args,flush=True)

def verify():
    cfg=protocol(key,'noise2self')
    assert cfg['torch']==REGISTRY[key]['torch']
    orig=read_state(rawfile,cfg)
    assert orig['epoch']==600
    bn=torch.load(bnfile,map_location='cpu',weights_only=True)
    direct=json.loads(oldfile.read_bytes())
    assert digest(oldfile)=='dc1cc53caf5347f1552d22ab6e38af73f74577c29ac0493786062b4c20f3b589'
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
    for state in (orig,bn):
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
    def put(i,y,x,name,idx,masked):
        m=models[idx]
        seed=stable_seed(0,'N2S-val',i)
        torch.cuda.synchronize()
        start=time.monotonic()
        pred=masked_prediction(lambda z:tiled(m,z),y,seed) if masked else tiled(m,y)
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
        y=draw(torch.from_numpy(clean.astype(np.float32)/255.).cuda(),'gp',seed,**params(key)).cpu().numpy()
        assert hashlib.sha256(memoryview(y)).hexdigest()==sha,('fixed Y mismatch',i)
        noisy=torch.from_numpy(y.transpose(2,0,1).copy()).unsqueeze(0).cuda()
        x=torch.from_numpy(clean.transpose(2,0,1).copy()).unsqueeze(0).cuda().float().div_(255.)
        old=direct['rows'][i-801]
        row=dict(image_id=i,y_sha256=sha,mask_seed=stable_seed(0,'N2S-val',i),
                 calibrated_direct={k:v for k,v in old.items() if k!='image_id'})
        for name,idx,masked in [('original_direct',0,False),('original_masked25',0,True),('calibrated_masked25',1,True)]:
            row[name]=put(i,noisy,x,name,idx,masked)
        rows.append(row)
        write_json(partial,dict(identity=identity,rows=rows))
        report('paired',len(rows),'seconds',round(time.monotonic()-start,3),'means',*[round(math.fsum(v[m]['projected_psnr'] for v in rows)/len(rows),5) for m in methods])
    assert len(rows)==100
    means={m:{k:math.fsum(v[m][k] for v in rows)/len(rows) for k in rows[0][m]} for m in methods}
    assert means['calibrated_direct']==direct['mean']
    write_json(full,dict(identity=identity,rows=rows,means=means))
    report('completed',means)

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1] in ['verify','evaluate']
    with exclusive(OUT/'fourway.lock'):
        verified=verify()
        if sys.argv[1]=='evaluate':
            card=os.environ['CUDA_VISIBLE_DEVICES']
            assert card.isdigit()
            gpu='gpu-'+os.uname().nodename+'-'+card+'.lock'
            gg=ROOT.parent/'noise2self_gg'/'locks'/gpu
            assert gg.is_file()
            with gg.open('a') as held:
                fcntl.flock(held,fcntl.LOCK_EX)
                with exclusive(ROOT/'locks'/gpu),exclusive(ROOT/'locks'/(key+'.lock')):
                    while True:
                        used=int(subprocess.check_output(['nvidia-smi','-i',card,'--query-gpu=memory.used','--format=csv,noheader,nounits']).strip())
                        if used<1000:break
                        report('waiting for free GPU',used)
                        time.sleep(15)
                    evaluate(verified)
