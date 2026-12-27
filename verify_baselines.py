"""Validate paired Noise2Self measurements and optionally run a CPU smoke test."""
from pathlib import Path
from release_sources import checked_source
import argparse, csv, json, hashlib, sys, math, statistics
root=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(models):
    idx=list(csv.DictReader((root/'NOISE2SELF_INDEX.csv').open()))
    assert len(idx)==len(set(r['group'] for r in idx))==6
    for row in idx:
        g=row['group']
        path=root/'noise2self'/(g+'.json')
        ref=json.loads(path.read_bytes())
        identity=ref['identity']
        p=identity['reference']['protocol']
        src=root/'src'/'comparisons'/('noise2self_gg' if g.startswith('gg') else 'noise2self_pg_gp')
        for filename, recorded in p['source'].items():
            if checked_source(src, filename, recorded) != src / filename:
                raise ValueError(f'Unexpected source filename: {filename}')
        worker='evaluate_four.py' if g=='gp_quarter' else 'masked25.py'
        checked_source(src.parent/'inference',worker,identity['original_script'])
        assert row['original_sha256']==identity['reference']['weights_sha256']
        assert row['calibrated_sha256']==identity['reference']['bn_sha256']
        assert int(row['mask_groups'])==identity['mask_groups']==25
        assert len(ref['rows'])==100
        for k in ['psnr','ssim']:
            val=statistics.mean(r['masked_bn25']['projected_'+k] for r in ref['rows'])
            assert math.isclose(val,float(row['clipped_'+k+('_db' if k=='psnr' else '')]),abs_tol=1e-10)
        assert identity['script']==digest(src.parent/'inference'/'masked_bn'/'maskfast.py')
        stats=json.loads((root/'noise2self'/(g+'_bn.json')).read_bytes())
        assert stats['meta']['source']==row['original_sha256']
        if models:
            assert (root/'NOISE2SELF_INDEX.csv').read_bytes()==(models/'NOISE2SELF_INDEX.csv').read_bytes()
            import torch,importlib.util
            torch.set_num_threads(1)
            path=src/'formal.py'
            spec=importlib.util.spec_from_file_location('formal',path)
            helper=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(helper)
            net=helper.DnCNN().eval()
            for which in ['original','calibrated']:
                ck=models/row[which]
                assert digest(ck)==row[which+'_sha256']
                state=torch.load(ck,weights_only=True,map_location='cpu')
                if which=='original':
                    assert state['config']==p and state['epoch']==600
                    original=state['model']
                else:
                    assert state['meta']==stats['meta']
                    for k,v in original.items():
                        if not k.endswith(('running_mean','running_var')):
                            assert torch.equal(v,state['model'][k]),k
                    for layer in stats['layers']:
                        for k in ('mean','var'):
                            t=state['model'][f"body.{layer['pos']}.running_{k}"]
                            assert torch.equal(t,torch.tensor(layer[k],dtype=t.dtype))
                net.load_state_dict(state['model'],strict=True)
                with torch.inference_mode():assert torch.isfinite(net(torch.zeros(1,3,32,32))).all()
            print(g, 'both snapshots verified')
    print('Six Noise2Self groups, training and inference sources, and masked results verified.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',type=Path)
    check(parser.parse_args().models)
