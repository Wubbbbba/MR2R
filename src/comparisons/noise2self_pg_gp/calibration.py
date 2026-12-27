import copy
import hashlib

import numpy as np
import torch

from formal import atomic_write, stable_seed, write_json
from methods import n2s_input
from layerwise_bn import calibrate
CROPS={
'gp_quarter':'091aae9567de578c87c3cce11918175f146edf7a0201dcfd5668c23313a95e39',
'pg_quarter':'33a26e9efb24e9d2ec71f68bebdd3fe3de1711110cd00cc7b9fd6bc051e4f7a3',
'gp_base':'2eb52cf4d8a4c7bd850caf022721b1ab1018bbce523c4d96f50828323dd0ed2c',
'pg_base':'089460d0940ead31f71e0095396825432047f8db45699978fce3f74d99b25947'}

MASKED_CROPS = {
    'gp_base': 'c67fd4289f6e3ad2b785ac3d69f9c94c549154d25e669f37c1ce6637a13a15ef',
    'gp_quarter': '330c6fa98d42c8fcf9909ab48161db880dfe48eb461e88d7c52c655e44662833',
    'pg_base': 'c5e160471554cf1c728c1256d4fc0244cc908cbca4daf7d1909d073408f8dfd4',
    'pg_quarter': 'c834665214cb4776c531bb7bc2e8bc418917e1f6c22d67603062c5bb770168b1',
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
