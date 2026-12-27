"""Rebuild a Noise2Self inference state from its E600 snapshot and DIV2K training images."""
from pathlib import Path
import argparse, hashlib, json, sys
root = Path(__file__).resolve().parent

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main(group, models, images, output):
    if output.exists():
        raise FileExistsError(output)
    folder = 'noise2self_gg' if group.startswith('gg_') else 'noise2self_pg_gp'
    sys.path.insert(0, str(root / 'src' / 'comparisons' / folder))
    import run
    import torch
    import numpy as np
    from PIL import Image
    from observations import seed_for, params, verify_manifest
    from formal import DnCNN, stable_seed, draw
    from methods import n2s_input
    from layerwise_bn import calibrate

    ref = json.loads((root / 'noise2self' / (group + '.json')).read_bytes())['identity']['reference']
    stats = json.loads((root / 'noise2self' / (group + '_bn.json')).read_bytes())
    meta = stats['meta']
    records = json.loads((root/'results'/'observations.json').read_bytes())[group]['inputs']
    assert verify_manifest(group, records) == ref['protocol']['manifest']
    assert torch.cuda.device_count() == 1 and str(torch.__version__) == ref['protocol']['torch']
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    path = models / 'checkpoints' / group / 'noise2self' / 'checkpoint_e600.pt'
    assert sha(path.read_bytes()) == meta['source'] == ref['weights_sha256']
    state = torch.load(path, weights_only=True, map_location='cpu')
    assert state['epoch'] == 600 and state['config'] == ref['protocol']
    model = DnCNN()
    model.load_state_dict(state['model'], strict=True)
    model.cuda().eval().requires_grad_(False)

    rng = np.random.default_rng(meta['crop_seed'])
    ids = rng.permutation(800) + 1
    buf = np.empty((800,512,512,3), dtype=np.float32)
    for j, idx in enumerate(ids):
        i = int(idx)
        with Image.open(images/f'{i:04d}.png') as im:
            x = np.array(im.convert('RGB'), dtype=np.uint8)
        seed = seed_for(group, i)
        y = draw(torch.from_numpy(x.astype(np.float32)/255.).cuda(), group[:2], seed, **params(group)).cpu().numpy()
        assert [i, seed, sha(y.tobytes())] == records[i-1], i
        a, b = [int(rng.integers(0,n-511)) for n in y.shape[:2]]
        buf[j] = y[a:a+512,b:b+512]
    assert sha(memoryview(buf)) == meta['raw_crop']
    for j, idx in enumerate(ids):
        gen = torch.Generator(device='cuda').manual_seed(stable_seed(0,'N2S-BN',int(idx)))
        u = torch.from_numpy(buf[j].transpose(2,0,1).copy()).unsqueeze(0).cuda()
        z, _ = n2s_input(u,gen)
        buf[j] = z[0].permute(1,2,0).cpu().numpy()
    assert sha(memoryview(buf)) == stats['input_sha256']
    new, layers = calibrate(model, torch.from_numpy(buf).permute(0,3,1,2), 4,
                            lambda i, _: print('BN',i,'/15',flush=True))
    assert len(layers)==15
    for k,v in new.state_dict().items():
        if not k.endswith(('running_mean','running_var')):
            assert torch.equal(v.cpu(),state['model'][k])
    for got, expected in zip(layers, stats['layers']):
        assert (got['pos'],got['n']) == (expected['pos'],expected['n'])
        for k in ['mean','var']:
            np.testing.assert_allclose(got[k], expected[k], rtol=1e-4, atol=1e-6)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as f:
        torch.save(dict(model=new.state_dict(), meta=dict(meta,script=sha(Path(__file__).read_bytes()))),f)

if __name__=='__main__':
    if not __debug__: raise SystemExit('Run without -O')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('group',choices=[f.stem for f in (root/'manifests').glob('*.json')])
    for k in ('models','images','output'):
        ap.add_argument('--'+k,type=Path,required=True)
    main(**vars(ap.parse_args()))
