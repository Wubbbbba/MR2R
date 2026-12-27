"""Verify every noisy observation. Keep only fixed noisy calibration crops and validation pairs."""
import sys,json,time,hashlib,os,fcntl
from pathlib import Path
import numpy as np, torch
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import stage
O=Path(__file__).resolve().parent
R=Path.cwd().parents[1]
S=R/'single_noise'
cache=Path('/tmp')/O.name
def sha(x):return hashlib.sha256(x).hexdigest()
def log(*a): print(time.strftime('%F %T',time.gmtime()),*a,flush=True)
def getbase(k):return S/'gaussian_run' if k=='gaussian' else S
def manifest(k):
    return Path('runs')/k/'fixed_y.json' if '_' in k else getbase(k)/k/'observations.json'
def src(k):return Path('runs')/k if '_' in k else getbase(k)/'batch4_600'/k
def tags(k):
    if '_' in k:
        sel=json.loads((src(k)/'formal_e600/selection.json').read_text())
        assert sel['epoch']==600 and sel['draws']==5 and sel['group']==k and sel['manifest']==sha(manifest(k).read_bytes())
        return ['supervised']+sorted(sel['scores'])
    return ['sup','a012','a015','a020','a030','a050']
def weights(k,t):
    d=src(k)/t
    cp=d/('checkpoint_e600.pt' if '_' in k else 'weights_600.pt')
    old=(d/'validation/e600.json' if t=='supervised' else d.parent/'formal_e600'/(t+'_clean.json')) if '_' in k else d/'final.json'
    a=json.loads(old.read_text())
    ref=a['identity'] if '_' in k else a
    assert ref['epoch']==600 and len(a.get('rows',a.get('per_image',[])))==100
    assert sha(cp.read_bytes())==ref['weights_sha256'],(k,t)
    p=json.loads((d/'protocol.json').read_text())
    assert p.get('manifest_sha256',p.get('data_sha256'))==sha(manifest(k).read_bytes())
    assert p.get('torch_version',p.get('torch'))==str(torch.__version__)
    return cp,ref['weights_sha256']
def prep(k):
    d=cache/k
    d.mkdir(parents=True,exist_ok=True)
    lock=(d/'prep.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    mixed='_' in k
    m=manifest(k).read_bytes()
    rows=json.loads(m)
    ts=tags(k)
    assert len(ts)==(10 if mixed else 6)
    for t in ts:weights(k,t)
    log('E600 VERIFIED',k,len(ts),sha(m))
    if (d/'ready.json').exists():
        assert json.loads((d/'ready.json').read_text())['manifest']==sha(m)
        return
    rng=np.random.default_rng(42171)
    ids=rng.permutation(np.arange(1,801)).tolist()
    pos={i:j for j,i in enumerate(ids)}
    crops=np.lib.format.open_memmap(d/'train.npy',mode='w+',dtype=np.float32,shape=(800,512,512,3))
    gaussian=Path('/tmp/gaussian_run_gaussian')
    cached=k=='gaussian' and (gaussian/'done').exists() and (gaussian/'done').read_bytes()==m
    def read(i):
        if cached:
            return tuple(np.load(gaussian/f'{i}{z}.npy',mmap_mode='r') for z in 'xy')
        val='DIV2K_valid_HR' if k.startswith('gg_') or k=='gaussian' else 'validation_HR_full'
        p=R/'data/DIV2K'/('DIV2K_train_HR' if i<=800 else val)/f'{i:04d}.png'
        with Image.open(p) as im:
            if i>800 and not mixed:
                u,v=round((im.width-512)/2),round((im.height-512)/2)
                im=im.crop((u,v,u+512,v+512))
            return np.array(im.convert('RGB'),dtype=np.uint8),None
    h=hashlib.sha256()
    coords=[]
    check={}
    order=ids+list(range(801,901))
    with ThreadPoolExecutor(2) as pool:
        jobs={}
        for j,i in enumerate(order):
            for l in range(j,min(j+3,900)):
                if l not in jobs:jobs[l]=pool.submit(read,order[l])
            x,y=jobs.pop(j).result()
            if mixed:
                index,seed,target=rows['inputs'][i-1]
                assert index==i
                y=stage.draw(torch.from_numpy(x.astype(np.float32)/255.).cuda(),k.split('_')[0],seed,**rows['params']).cpu().numpy()
            else:
                shape,seed,clean,target=rows[str(i)]
                assert list(x.shape)==shape and sha(memoryview(x))==clean,(k,i,'clean')
                if y is None:
                    torch.cuda.manual_seed(seed)
                    a=torch.from_numpy(x).cuda().float()/255
                    if k=='gaussian': y=a+.1*torch.randn_like(a)
                    elif k=='poisson': y=torch.poisson(a*2)*.5
                    elif k=='gamma':y=torch._standard_gamma(torch.full_like(a,5.))*a/5
                    else: raise ValueError(k)
                    y=y.cpu().numpy()
            assert y.dtype==np.float32 and sha(memoryview(y))==target,(k,i,'Y mismatch')
            if i<=800:
                a,b=int(rng.integers(0,y.shape[0]-511)),int(rng.integers(0,y.shape[1]-511))
                coords.append([i,a,b])
                tile=y[a:a+512,b:b+512].copy()
                h.update(memoryview(tile))
                crops[pos[i]]=tile
            else:
                np.save(d/f'{i}x.npy',x)
                np.save(d/f'{i}y.npy',y)
                check[i]=[sha(memoryview(x)),target]
            if (j+1)%100==0 or j==0:log('verified',k,j+1)
    crops.flush()
    record=dict(manifest=sha(m),ids=ids,coords=coords,crop_seed=42171,crops=h.hexdigest(),validation=check)
    (d/'tmp.json').write_text(json.dumps(record))
    os.replace(d/'tmp.json',d/'ready.json')
    log('READY',k,record['crops'])
if __name__=='__main__':
    for key in sys.argv[1:]:prep(key)
