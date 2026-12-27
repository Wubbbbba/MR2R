import copy
import hashlib

import numpy as np
import torch

from formal import atomic_write, stable_seed, write_json
from methods import n2s_input
from layerwise_bn import calibrate
from observations import REGISTRY
CROPS={g:r['bn_crops'] for g,r in REGISTRY.items()}

MASKED_CROPS = {
    'gg_base': 'b5f014de2cc1bf8a6ece49ff93edb9a9315cc1bb1f48c290d9c8b7b18c246cf8',
    'gg_quarter': '1ef6c7e9fbbdf999dcdae5702fe53658b348edd78640653ae0ea83281d443281',
}


def crops(train, cfg):
    if len(train) != 800:
        raise ValueError("Expected 800 training observations")
    rng = np.random.default_rng(42171)
    ids = rng.permutation(800) + 1
    buf = np.empty((800, 512, 512, 3), dtype=np.float32)
    for j, image_id in enumerate(ids):
        y = train[image_id - 1]
        a, b = [int(rng.integers(0, n-511)) for n in y.shape[:2]]
        buf[j] = y[a:a+512, b:b+512]
    if cfg['group'].startswith('gp_'):
        buf *= cfg['params']['gamma']
    if hashlib.sha256(memoryview(buf)).hexdigest() != CROPS[cfg['group']]:
        raise ValueError('Noisy crop digest mismatch')

    count = 0
    for j, image_id in enumerate(ids):
        seed = stable_seed(0, 'N2S-BN', int(image_id))
        gen = torch.Generator(device='cuda').manual_seed(seed)
        y = torch.from_numpy(buf[j].transpose(2, 0, 1).copy()).unsqueeze(0).cuda()
        z, mask = n2s_input(y, gen)
        count += int(mask.sum())
        buf[j] = z[0].permute(1, 2, 0).cpu().numpy()
    digest = hashlib.sha256(memoryview(buf)).hexdigest()
    if digest != MASKED_CROPS[cfg['group']]:
        raise ValueError('Masked crop digest mismatch')
    return torch.from_numpy(buf).permute(0, 3, 1, 2), count / (800 * 512**2)


def recalibrate(model, prepared, folder, cfg, sha):
    path = folder / 'masked_bn.pt'
    stats_path = folder / 'masked_bn.json'
    group = cfg['group']
    meta = dict(source=sha, config=cfg, crop_seed=42171, raw_crop=CROPS[group],
                input_sha256=MASKED_CROPS[group], groups=25, phase=0,
                mask_seed="stable_seed(0,'N2S-BN',image_id)")
    cached = path.exists()
    if cached:
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if ck['meta'] != meta:
            raise ValueError('Masked BN checkpoint mismatch')
        new = copy.deepcopy(model).eval()
        new.load_state_dict(ck['model'], strict=True)
    else:
        mm = torch.backends.cuda.matmul.allow_tf32
        cv = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            inputs, fraction = prepared
            new, stats = calibrate(model, inputs, 4, lambda j, _: print('BN', group, j, flush=True))
            if len(stats) != 15 or any(s['n'] != 800 * 512**2 for s in stats):
                raise ValueError('Unexpected BN layer or sample count')
        finally:
            torch.backends.cuda.matmul.allow_tf32 = mm
            torch.backends.cudnn.allow_tf32 = cv
    for k, v in model.state_dict().items():
        if not k.endswith(('running_mean', 'running_var')) and not torch.equal(v, new.state_dict()[k]):
            raise ValueError(f'Calibration changed {k}')
    if not cached:
        write_json(stats_path, dict(meta=meta, mask_fraction=fraction, layers=stats))
        atomic_write(path, lambda f: torch.save(dict(meta=meta, model=new.state_dict()), f))
    return new.eval()
