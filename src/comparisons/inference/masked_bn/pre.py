from pathlib import Path
import hashlib,json,sys
w=Path(__file__).resolve().parent
root=w.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_bytes())
def audit(g):
 e=obj(w/'expected.json')[g]
 src=root/('noise2self_gg' if g.startswith('gg_') else 'noise2self_pg_gp')
 old=(src/'gp_quarter_diagnostics' if g=='gp_quarter' else root/'original_bn_evaluation'/g/'masked')/'paired.json'
 assert sha(old)==e['hash'],('scores',g)
 rows=obj(old);ref=rows['identity']['reference'];cfg=ref['protocol']
 ck=src/'results'/g/'noise2self'/'checkpoint_e600.pt'
 assert sha(ck)==ref['weights_sha256'] and ref['epoch']==600 and cfg['group']==g
 assert cfg['method']=='noise2self' and rows['identity']['mask_groups']==25
 for f,h in cfg['source'].items():assert sha(src/f)==h,f
 mf=src/(g+'.json') if g.startswith('gg') else root/'mixed_noise'/'training'/'runs'/g/'fixed_y.json'
 a=obj(mf)
 assert len(a['inputs'])==900 and a['key']==g
 assert all(i['image_id']==j and i['y_sha256']==a['inputs'][j-1][-1] for j,i in enumerate(rows['rows'],801))
 print('VERIFIED',g,e['psnr'],e['ssim'],flush=True)
 return src,ck,cfg,a['inputs'],rows
if __name__=='__main__':
 for g in obj(w/'expected.json'):audit(g)
