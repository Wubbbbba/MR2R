import os,sys,hashlib,json,fcntl
from pathlib import Path
import torch,numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
data=root.parent/'data/DIV2K'
def cache(k):
    assert k=='gaussian'
    return Path('/tmp')/(root.name+'_'+k)
def digest(x):
    return hashlib.sha256(memoryview(x)).hexdigest()
def save(p,x):
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f: np.save(f,x,allow_pickle=False)
    tmp.replace(p)
def prepare(k):
    dest=cache(k)
    dest.mkdir(mode=0o700,exist_ok=True)
    lock=open(dest/'lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    ref=root/k/'observations.json'
    if ref.exists() and (dest/'done').exists() and (dest/'done').read_bytes()==ref.read_bytes(): return
    info={}
    def decode(i):
        p=data/('DIV2K_train_HR' if i<=800 else 'DIV2K_valid_HR')/('%04d.png'%i)
        with Image.open(p) as im:
            if i>800:
                u,v=round((im.width-512)/2),round((im.height-512)/2)
                assert min(u,v)>=0
                im=im.crop((u,v,u+512,v+512))
            x=np.asarray(im.convert('RGB')).copy()
        assert min(x.shape[:2])>=512 and x.dtype==np.uint8
        return i,x
    from concurrent.futures import ThreadPoolExecutor
    pool=ThreadPoolExecutor(max_workers=2)
    jobs={i:pool.submit(decode,i) for i in range(1,5)}
    for i in range(1,901):
        _,x=jobs.pop(i).result()
        if i+4<=900: jobs[i+4]=pool.submit(decode,i+4)
        seed=2026121700+i+20000
        torch.cuda.manual_seed(seed)
        a=torch.from_numpy(x).cuda().float()/255
        y=(a+.1*torch.randn_like(a)).cpu().numpy()
        assert np.isfinite(y).all()
        info[str(i)]=[list(x.shape),seed,digest(x),digest(y)]
        save(dest/f'{i}x.npy',x)
        save(dest/f'{i}y.npy',y)
        if i==1 or i%50==0: print(k,i,'of 900',flush=True)
    out=json.dumps(info,sort_keys=True).encode()
    if ref.exists(): assert ref.read_bytes()==out,'data mismatch'
    else:
        ref.with_suffix('.tmp').write_bytes(out)
        ref.with_suffix('.tmp').replace(ref)
    (dest/'done').write_bytes(out)
    print('READY',k,hashlib.sha256(out).hexdigest())
if __name__=='__main__': prepare(sys.argv[1])
