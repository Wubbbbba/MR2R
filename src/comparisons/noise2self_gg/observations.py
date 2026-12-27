"""Regenerate each noisy DIV2K observation and verify its checksum."""
import hashlib
import json
from pathlib import Path

import torch
import numpy as np
from PIL import Image

from formal import derive_seed, draw

ROOT = Path(__file__).resolve().parent
REGISTRY = json.loads((ROOT / 'registry.json').read_bytes())


def params(group):
    if group not in REGISTRY:
        raise ValueError(group)
    if group.endswith('_quarter'):
        return dict(gamma=.0625, sigma=.125, ell=16)
    return dict(gamma=.25, sigma=.25, ell=4)


def seed_for(group, i):
    kind, level = group.split('_')
    base = 20261209 if level=='quarter' else 20261202
    return derive_seed('fixed-observation-v1', base, kind, 'train' if i<=800 else 'val', i)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def verify_manifest(group, hashes):
    ref = REGISTRY[group]
    if len(hashes)!=900 or any(r[:2]!=[i,seed_for(group,i)] for i,r in enumerate(hashes,1)):
        raise ValueError("Unexpected observation IDs or seeds")
    if fingerprint(hashes[:800]) != ref['train_sha256']:
        raise ValueError("Mismatch with original 800 training observations")
    raw = dict(key=group,params=params(group),inputs=hashes)
    if fingerprint(raw)!=ref['manifest']:
        raise ValueError("Mismatch with original 900-scene manifest")
    return ref['manifest']


def paths(data, group):
    val = 'DIV2K_valid_HR' if (data / 'DIV2K_valid_HR').is_dir() else 'validation_HR_full'
    files = [data / ('DIV2K_train_HR' if i<=800 else val) / f'{i:04d}.png' for i in range(1,901)]
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f)
    return files


@torch.no_grad()
def stage(data, group, keep=True):
    kind = group.split('_')[0]
    p = params(group)
    train, val, hashes = [], [], []
    import io
    from concurrent.futures import ThreadPoolExecutor
    ref_raw=(ROOT/(group+'.json')).read_bytes()
    assert hashlib.sha256(ref_raw).hexdigest()==REGISTRY[group]['manifest']
    ref=json.loads(ref_raw)['inputs']
    files=paths(data,group)
    def source():
        with ThreadPoolExecutor(3) as pool:
            jobs={}
            for j in range(len(files)):
                for k in range(j,min(j+5,len(files))):
                    if k not in jobs:
                        jobs[k]=pool.submit(files[k].read_bytes)
                yield j+1,files[j],jobs.pop(j).result()
    for i,path,png in source():
        with Image.open(io.BytesIO(png)) as im:
            x = np.array(im.convert('RGB'), dtype=np.uint8)
        if min(x.shape[:2]) < 512:
            raise ValueError(path)
        seed = seed_for(group,i)
        y = draw(torch.from_numpy(x.astype(np.float32)/255.).cuda(), kind, seed, **p).cpu().numpy()
        hashes.append([i, seed, hashlib.sha256(memoryview(y)).hexdigest()])
        if hashes[-1]!=ref[i-1]:
            raise ValueError(f'Original GG observation differs: {group} {i}')
        if keep and i<=800:
            if kind=='gp':
                counts = y / p['gamma']
                if counts.max()>=65536 or not np.array_equal(counts.astype(np.uint16), counts):
                    raise ValueError("GP count compression would lose information")
                y = counts.astype(np.uint16)
            train.append(y)
        elif keep:
            val.append((i, y, path))
        if i==1 or i%50==0:
            print('observations',group,i,flush=True)
    manifest=verify_manifest(group,hashes)
    print('fixed Y verified',group,manifest,flush=True)
    return train,val


class NoisyCrops(torch.utils.data.Dataset):
    def __init__(self, ys, group):
        if len(ys)!=800:
            raise ValueError("Expected 800 training images")
        self.ys = ys
        self.scale = params(group)['gamma'] if group.startswith('gp_') else 1.

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, idx):
        ident = idx+1
        y = self.ys[idx]
        rng = np.random.default_rng(derive_seed('crop',0,self.epoch,ident))
        r,c = [int(rng.integers(n-511)) for n in y.shape[:2]]
        crop = y[r:r+512,c:c+512].transpose(2,0,1)
        tensor = torch.from_numpy(np.array(crop,dtype=np.float32,order='C',copy=True))
        if self.scale!=1:
            tensor.mul_(self.scale)
        return {'id':ident,'y':tensor}
