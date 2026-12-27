"""List Noise2Self settings, verify data, train or evaluate a model. The default action is plan."""
import argparse
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION","python")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE","0")

import torch
from experiment import fit, evaluate, protocol, digest
from calibration import CROPS, crops
from observations import REGISTRY, stage


@contextmanager
def exclusive(file):
    import fcntl
    file.parent.mkdir(exist_ok=True,parents=True)
    with file.open('a') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Already in use: {file}') from None
        yield


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'verify-data', 'train', 'evaluate', 'masked25'],
                        nargs='?', default='plan')
    parser.add_argument('--data', type=Path, help='DIV2K root directory')
    parser.add_argument('--groups', choices=sorted(CROPS), nargs='+')
    parser.add_argument('--method', choices=['noise2self'], default='noise2self')
    parser.add_argument('--output', type=Path, default=Path('work/noise2self'))
    args = parser.parse_args(argv)
    if args.action != 'plan' and not (args.data and args.groups):
        parser.error('Specify --data and --groups')
    if args.groups and len(set(args.groups)) != len(args.groups):
        parser.error('Duplicate group')
    return args


def complete(folder, cfg):
    for label, name in [('masked_bn25', 'masked_bn.pt'), ('original_masked25', 'checkpoint_e600.pt')]:
        path = folder / (label + '.json')
        if not path.exists():
            return False
        saved = json.loads(path.read_bytes())
        info = saved['identity']
        if (info['protocol'] != cfg or info['inference'] != label or info['epoch'] != 600 or
                info['weights_sha256'] != digest(folder / 'checkpoint_e600.pt') or
                info['bn_sha256'] != digest(folder / name) or
                [r['image_id'] for r in saved['rows']] != list(range(801, 901))):
            raise ValueError(f'Inconsistent result: {path}')
    return True


def main(argv):
    args = arguments(argv)
    if args.action == 'plan':
        for g in args.groups or sorted(CROPS):
            print(g, 'Noise2Self | 600 epochs | 800 crops | 25 masks | calibrated and original BN')
        return
    if sys.platform != 'linux' or not __debug__:
        raise RuntimeError('Linux and enabled Python assertions required')
    for g in args.groups:
        version = REGISTRY[g]['torch']
        if str(torch.__version__) != version:
            raise RuntimeError(f'{g} requires PyTorch {version}, found {torch.__version__}')
    if not os.environ.get('CUDA_VISIBLE_DEVICES', '').isdigit() or torch.cuda.device_count() != 1:
        raise RuntimeError('CUDA_VISIBLE_DEVICES must contain one GPU index')
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device_id = str(getattr(torch.cuda.get_device_properties(0), 'uuid',
                            os.uname().nodename + '-' + os.environ['CUDA_VISIBLE_DEVICES']))
    locks = args.output / 'locks'
    with exclusive(locks / ('gpu-' + device_id + '.lock')):
        for g in args.groups:
            with exclusive(locks / (g + '.lock')):
                cfg = protocol(g, args.method)
                folder = args.output / g
                if args.action == 'train' and complete(folder, cfg):
                    print('Complete', folder, flush=True)
                    continue
                train, val = stage(args.data.resolve(), g)
                prepared = None
                if args.action == 'verify-data' or not (folder / 'masked_bn.pt').exists():
                    prepared = crops(train, cfg)
                    print('Masked inputs verified', g, flush=True)
                if args.action == 'train':
                    fit(train, folder, cfg)
                    torch.cuda.empty_cache()
                del train
                if args.action != 'verify-data':
                    evaluate(val, folder, cfg, prepared)
                    torch.cuda.empty_cache()
                del prepared, val


if __name__ == '__main__':
    main(sys.argv[1:])
