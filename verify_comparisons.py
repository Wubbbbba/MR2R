import json, csv, hashlib, math
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent
def rows(name):
 with (root/name).open(encoding='utf-8-sig',newline='') as file:return list(csv.DictReader(file))
def obj(name):return json.loads((root/name).read_bytes())
def check(a,b):
 assert math.isclose(float(a),float(b),abs_tol=5e-12), (a,b)
groups=['pg_quarter','pg_base','gg_quarter','gg_base','gp_quarter','gp_base']
sets=['Kodak24','CBSD68']
sup='supervised'
obs=obj('results/observations.json')
idx={(r['group'],r['model']):r for r in rows('MODEL_INDEX.csv')}
div=rows('results/per_image.csv')
plan=obj('external/protocol.json'); lock=obj('external/locked_choices.json')
assert lock['protocol']==hashlib.sha256((root/'external/protocol.json').read_bytes()).hexdigest()
assert plan['J']==30
divm={}; sel={}; n2={}; times={}; skips={}
for g in groups:
 divm[g]={}
 for t,h in plan['groups'][g]['models'].items():
  A=[r for r in div if r['group']==g and r['model']==t]
  assert len(A)==100 and {int(r['image']) for r in A}==set(range(801,901))
  assert idx[g,t]['calibrated_sha256']==h
  divm[g][t]={k:mean(float(r[k]) for r in A) for k in ['clipped_psnr_db','clipped_ssim','MSE']+(['Q'] if t!=sup else [])}
  for k,v in divm[g][t].items():check(v,idx[g,t][k])
 c=[t for t in divm[g] if t!=sup]
 sel[g]=min(c,key=lambda t:divm[g][t]['Q'])
 assert sel[g]==plan['groups'][g]['div2k']==min(c,key=lambda t:divm[g][t]['MSE'])
 a=obj('noise2self/'+g+'.json');z=a['rows'];ref=a['identity']['reference'];p=ref['protocol']
 assert ref['epoch']==600 and p['method']=='noise2self' and p['group']==g and a['identity']['mask_groups']==25
 assert p['lr']==[[1,200,.001],[201,330,.0001],[331,600,.00001]] and p['batch_size']==4 and p['train']==800
 assert len(z)==100 and {r['image_id'] for r in z}==set(range(801,901))
 assert all(obs[g]['inputs'][r['image_id']-1][2]==r['y_sha256'] for r in z)
 H=obj('noise2self/'+g+'_history.json')
 assert [r['epoch'] for r in H]==list(range(1,601))
 assert all(r['updates']+r['amp_skips']==200 for r in H)
 skips[g]=sum(r['amp_skips'] for r in H);times[g]=sum(r['seconds'] for r in H)/3600
 n2[g]={}
 for m in a['means']:
  n2[g][m]={k:mean(r[m][k] for r in z) for k in a['means'][m]}
  for k,v in n2[g][m].items():check(v,a['means'][m][k])
print('DIV2K verified: 6000 core and 600 matched Noise2Self records.')
mode='masked_bn25'
r=rows('external/independent_per_image.csv')
ext={};hits={}
states={(a['dataset'],a['group'],a['model']):a for a in rows('external/independent_models.csv')}
assert len(r)==5520 and len(states)==120 and all(a['protocol']==lock['protocol'] for a in r)
for ds,n in zip(sets,[24,68]):
 ext[ds]={};hits[ds]={}
 for g in groups:
  z=ext[ds][g]={};ch=lock['selections'][ds+'_'+g]
  for t in divm[g]:
   a=[i for i in r if (i['dataset'],i['group'],i['model'])==(ds,g,t)]
   assert len(a)==n and {i['image'] for i in a}==set(plan['images'][ds])
   keys=['psnr_db','ssim','raw_mse','mse']+(['Q'] if t!=sup else [])
   z[t]={k:mean(float(i[k]) for i in a) for k in keys}
   for k,v in z[t].items():check(v,states[ds,g,t][k])
   if t!=sup:check(z[t]['Q'],ch['Q'][t])
  c=sorted(t for t in z if t!=sup)
  q=min(c,key=lambda t:z[t]['Q']); m=min(c,key=lambda t:z[t]['raw_mse']); b=max(c,key=lambda t:z[t]['psnr_db'])
  assert ch['chosen']==q and ch['div2k']==sel[g]
  hits[ds][g]=[sel[g],q,m,b,sup]
 print(ds,'frozen, reselected, reference PSNR',*[round(mean(ext[ds][g][hits[ds][g][i]]['psnr_db'] for g in groups),6) for i in (0,1,4)],'hits',*[sum(h[1]==h[i] for h in hits[ds].values()) for i in (2,3)])
print('DIV2K means',*[round(mean(n2[g][mode][k] for g in groups),7) for k in ['projected_psnr','projected_ssim']],round(mean(divm[g][sel[g]]['clipped_psnr_db']-n2[g][mode]['projected_psnr'] for g in groups),7))

baseline={r['group']:r for r in rows('NOISE2SELF_INDEX.csv')}
assert set(baseline)==set(groups)
for g in groups:
 r=baseline[g]
 a=obj('noise2self/'+g+'.json')
 m=a['identity']['calibration']
 stats=obj('noise2self/'+g+'_bn.json')
 assert m['calibrated']==r['calibrated_sha256'] and m['source']==r['original_sha256']
 assert a['identity']['reference']['inference']==mode
 assert m['train']==800 and m['phase']==0 and m['groups']==25 and m['crop_seed']==42171
 assert all(m[k]==v for k,v in stats['meta'].items())
 assert len(stats['layers'])==15 and all(t['n']==800*512**2 for t in stats['layers'])
 for k,column in [('psnr','clipped_psnr_db'),('ssim','clipped_ssim')]:
  check(n2[g][mode]['projected_'+k],r[column])
  check(n2[g]['original_masked25']['projected_'+k],r['original_bn_'+k+('_db' if k=='psnr' else '')])
 check(n2[g][mode]['forward_seconds'],r['mean_forward_seconds'])
 assert [x['image_id'] for x in a['rows']]==list(range(801,901))
example_rows=rows('examples.csv')
assert len(example_rows)==10 and {x['group'] for x in example_rows if x['dataset']=='DIV2K'}==set(groups)
for x in example_rows:
 ds,g,i=x['dataset'],x['group'],x['image']
 assert int(x['size'])=={'DIV2K':112,'Kodak24':224,'CBSD68':128}[ds]
 assert min(int(x['left']),int(x['top']))>=0
 check(x['tau'],int(sel[g][3:])/100)
 if ds=='DIV2K':
  side=int(x['size'])
  assert int(x['main_size'])==side
  top,left=int(x['main_top']),int(x['main_left'])
  assert min(top,left)>=0
  assert abs(top-int(x['top']))>=side or abs(left-int(x['left']))>=side
  for field in ('main_panel_hash','panel_hash'):
   assert len(x[field])==64 and len(bytes.fromhex(x[field]))==32
  assert x['panel_hash']!=x['main_panel_hash']
  item=obj('noise2self/'+g+'.json')['rows'][int(i)-801]
  assert item['y_sha256']==x['observed_hash']
  check(item[mode]['projected_psnr'],x['psnr_noise2self'])
  scores={v['model']:v['clipped_psnr_db'] for v in div if v['group']==g and int(v['image'])==int(i)}
 else:
  assert plan['images'][ds][i]['observations'][g]['Y']==x['observed_hash']
  scores={v['model']:v['psnr_db'] for v in rows('external/independent_per_image.csv') if v['dataset']==ds and v['image']==i and v['group']==g}
 check(scores[sel[g]],x['psnr_ours'])
 check(scores['supervised'],x['psnr_supervised'])
print('Verified two crops for each of six DIV2K images and four independent test examples.')
