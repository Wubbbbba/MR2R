"""Replay one released E600 Noise2Self model on fixed full-resolution DIV2K inputs."""
import argparse,json,sys,hashlib,os,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
def replay(group,models,images,output,original_bn):
    folder='noise2self_gg' if group.startswith('gg_') else 'noise2self_pg_gp'
    sys.path.insert(0,str(root/'src'/'comparisons'/folder))
    import run,torch,numpy as np
    from PIL import Image
    from formal import DnCNN,tiled,draw,stable_seed
    from experiment import digest,score
    from methods import masked_prediction
    from observations import params,seed_for
    assert not output.exists() and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    data=json.loads((root/'noise2self'/(group+'.json')).read_bytes())
    ref=data['identity']['reference']
    assert str(torch.__version__)==ref['protocol']['torch']
    mode='original_masked25' if original_bn else 'masked_bn25'
    filename='checkpoint_e600.pt' if original_bn else 'calibrated.pt'
    ck=models/'checkpoints'/group/'noise2self'/filename
    assert digest(ck)==ref['weights_sha256' if original_bn else 'bn_sha256']
    state=torch.load(ck,map_location='cpu',weights_only=True)
    if original_bn:
        assert state['config']==ref['protocol'] and state['epoch']==600
    else:
        assert state['meta']==json.loads((root/'noise2self'/(group+'_bn.json')).read_bytes())['meta']
    model=DnCNN()
    model.load_state_dict(state['model'],strict=True)
    model.cuda().eval()
    out=[]
    with torch.inference_mode():
        for row in data['rows']:
            i=row['image_id']
            with Image.open(images/f'{i:04d}.png') as im: a=np.array(im.convert('RGB'),dtype=np.uint8)
            y=draw(torch.from_numpy(a.astype(np.float32)/255.).cuda(),group[:2],seed_for(group,i),**params(group)).cpu().numpy()
            assert hashlib.sha256(y.tobytes()).hexdigest()==row['y_sha256'],i
            noisy=torch.from_numpy(y.transpose(2,0,1).copy()).unsqueeze(0).cuda()
            pred=masked_prediction(lambda t:tiled(model,t),noisy,stable_seed(0,'N2S-val',i))
            clean=torch.from_numpy(a.transpose(2,0,1).copy()).unsqueeze(0).cuda().float().div_(255.)
            out.append(dict(image_id=i,**score(pred,clean)))
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f: json.dump(out,f,indent=2,allow_nan=False)
    for k in ('projected_psnr','projected_ssim'):
        print(group,k,statistics.mean(x[k] for x in out),'archived',data['means'][mode][k])
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('group',choices=[m.stem for m in (root/'manifests').glob('*.json')])
    for k in ('models','images','output'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--original-bn',action='store_true',help='Replay the original BN comparison instead of masked-input calibration')
    replay(**vars(p.parse_args()))
