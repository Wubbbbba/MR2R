"""Prepare an isolated Linux replay directory for the two external datasets."""
from pathlib import Path
import hashlib,shutil,json,zipfile,argparse
from release_sources import checked_source
root=Path(__file__).resolve().parent
def stage(models,output,kodak,cbsd):
    plan=json.loads((root/'external/protocol.json').read_bytes())
    output.mkdir(exist_ok=False,parents=True)
    work=output/'evaluation'
    work.mkdir()
    for name,h in plan['implementation'].items():
        src=checked_source(root/'src'/'comparisons'/'independent_evaluation',name,h)
        shutil.copy2(src,work/src.name)
    shutil.copy2(root/'MODEL_INDEX.csv',work/'MODEL_INDEX.csv')
    shutil.copy2(kodak,work/'kodak.zip')
    shutil.copy2(cbsd,work/'CBSD68.tar.gz')
    with zipfile.ZipFile(work/'gg.zip','x') as z:
        for g,group in plan['groups'].items():
            for tag,h in group['models'].items():
                rel=Path(g)/tag/'calibrated.pt'
                f=models/'checkpoints'/rel
                assert hashlib.sha256(f.read_bytes()).hexdigest()==h
                if g.startswith('gg'):z.write(f,rel.as_posix())
                else:
                    dest=output/'bn_calibration'/rel
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(f,dest)
    print('60 calibrated models verified and staged in',work)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('models','output','kodak','cbsd'):p.add_argument('--'+arg,required=True,type=Path)
    stage(**vars(p.parse_args()))
