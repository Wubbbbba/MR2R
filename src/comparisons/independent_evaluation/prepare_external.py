import hashlib,io,zipfile,tarfile,csv,os,json,sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from stage import draw
from fixed_observations import derive_seed
sha=lambda b:hashlib.sha256(b).hexdigest()
def freeze(path,data):
 raw=json.dumps(data,indent=1,sort_keys=True,allow_nan=False).encode()
 if path.exists():assert path.read_bytes()==raw,path
 else:
  with path.open("xb") as f:f.write(raw)
data={}
with zipfile.ZipFile('kodak.zip') as z:
 fs=sorted(n for n in z.namelist() if n.endswith('.png'))
 assert hashlib.md5(''.join(hashlib.md5(z.read(n)).hexdigest() for n in fs).encode()).hexdigest()=='5b16b585b8f20e8ea62af85837d40e40'
 data['Kodak24']={Path(n).stem:z.read(n) for n in fs}
assert sha(Path('CBSD68.tar.gz').read_bytes())=='9f3189a2df750bf213308a719db520965e6d2183a91dc8d8d7661a83391f7c9e'
with tarfile.open('CBSD68.tar.gz') as t:
 data['CBSD68']={Path(n).stem:t.extractfile(n).read() for n in sorted(t.getnames()) if n.endswith('.png')}
assert list(map(len,data.values()))==[24,68]
idx=list(csv.DictReader(open('MODEL_INDEX.csv')))
plan=dict(J=30,seed=20261222,choice='min mean Q raw per dataset/group; ties smaller tau',frozen='DIV2K Q selection',groups={},images={},torch=str(torch.__version__),implementation={p.name:sha(p.read_bytes()) for p in Path('.').glob('*.py')})
for path in ('weights','X','Y','scores','pred','metrics','locks'):Path(path).mkdir(exist_ok=True)
gg=zipfile.ZipFile('gg.zip')
for row in idx:
 g,t=row['group'],row['model']
 if '_' not in g:continue
 k,l=g.split('_')
 if g not in plan['groups']:
  p=dict(gamma=.0625,sigma=.125,ell=16) if l=='quarter' else dict(gamma=.25,sigma=.25,ell=4)
  plan['groups'][g]=dict(params=p,models={})
 entry=plan['groups'][g]
 rel=f'{g}/{t}/calibrated.pt'
 content=gg.read(rel) if k=='gg' else (Path('../bn_calibration')/rel).read_bytes()
 assert sha(content)==row['calibrated_sha256'],(g,t)
 ck=torch.load(io.BytesIO(content),map_location='cpu',weights_only=True)
 m=ck['meta']
 assert (m['group'],m['tag'],m['epoch'],m['images'])==(g,t,600,800)
 dst=Path(f'weights/{g}_{t}.pt')
 if not dst.exists():dst.write_bytes(content)
 assert sha(dst.read_bytes())==sha(content)
 entry['models'][t]=sha(content)
 if row['Q_selected']=='1':entry['div2k']=t
assert len(plan['groups'])==6 and all(len(e['models'])==10 and e['div2k'] in e['models'] for e in plan['groups'].values())
print('60 calibrated weights verified',flush=True)
hashes=set()
for dataset,files in data.items():
 plan['images'][dataset]={}
 for name,content in files.items():
  im=Image.open(io.BytesIO(content))
  assert im.mode=='RGB'
  x=np.array(im)
  hx=sha(x.tobytes())
  assert hx not in hashes
  hashes.add(hx)
  path=Path(f'X/{dataset}_{name}.npy')
  if not path.exists():np.save(path,x)
  assert sha(np.load(path).tobytes())==hx
  rec=dict(hw=list(x.shape[:2]),X=hx,observations={})
  for g,e in plan['groups'].items():
   seed=derive_seed('external-fixed-v1',plan['seed'],dataset,g,name)
   y=draw(torch.from_numpy(x.astype(np.float32)/255.).cuda(),g.split('_')[0],seed,**e['params']).cpu().numpy()
   hy=sha(y.tobytes())
   path=Path(f'Y/{dataset}_{name}_{g}.npy')
   if not path.exists():np.save(path,y)
   assert sha(np.load(path).tobytes())==hy
   rec['observations'][g]=dict(seed=seed,Y=hy)
  plan['images'][dataset][name]=rec
 print('fixed input',dataset,len(files),flush=True)
freeze(Path('protocol.json'),plan)
print('ready',sha(Path('protocol.json').read_bytes()),flush=True)
