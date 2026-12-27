"""Compare fixed DIV2K scales with scales selected by Q on Kodak24 and CBSD68."""
from pathlib import Path
import json,csv,hashlib,statistics,math,sys,time,zipfile,os
sha=lambda b:hashlib.sha256(b).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def save(name,rows):
 with open(name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader()
  w.writerows(rows)
def summary():
 P=read('protocol.json')
 ph=sha(Path('protocol.json').read_bytes())
 assert len(P['groups'])==6 and P['J']==30
 index=list(csv.DictReader(open('MODEL_INDEX.csv')))
 locks=read('locked_choices.json')
 assert locks['protocol']==ph and len(locks['selections'])==12
 records=[]
 means=[]
 groups=[]
 for ds,n in [('Kodak24',24),('CBSD68',68)]:
  assert len(P['images'][ds])==n
  for g in ('pg_quarter','pg_base','gg_quarter','gg_base','gp_quarter','gp_base'):
   group=P['groups'][g]
   assert [r['model'] for r in index if r['group']==g and r['Q_selected']=='1']==[group['div2k']]
   lock=locks['selections'][ds+'_'+g]
   values={}
   tags=sorted(t for t in group['models'] if t!='supervised')
   assert len(tags)==9
   for t in tags+['supervised']:
    key=ds+'_'+g+'_'+t+'.json'
    a=read('scores/'+key)
    b=read('metrics/'+key)
    assert set(a)==set(b)==set(P['images'][ds])
    if t!='supervised':
     assert sha(Path('scores',key).read_bytes())==lock['files'][t]
    for i,r in b.items():
     assert r['protocol']==ph and all(r[k]==v for k,v in a[i].items())
     assert abs(r['psnr_db']+10*math.log10(r['mse']))<1e-9 and r['mse']<=r['raw_mse']+1e-10
     assert (r['Q'] is None)==(t=='supervised')
     records.append(dict(dataset=ds,group=g,model=t,image=i,**r))
    metrics={k:statistics.mean(r[k] for r in b.values()) for k in ['raw_mse','mse','psnr_db','ssim','seconds']}
    q=statistics.mean(r['Q'] for r in a.values()) if t!='supervised' else None
    if q is not None:assert q==lock['Q'][t]
    values[t]=dict(dataset=ds,group=g,model=t,count=n,Q=q,**metrics)
    means.append(values[t])
   rank=lambda k:sorted(tags,key=lambda t:values[t][k])
   q,m=rank('Q'),rank('raw_mse')
   sel=q[0];best=m[0];top=max(tags,key=lambda t:values[t]['psnr_db'])
   assert sel==lock['chosen']
   v=values[sel];f=values[group['div2k']];s=values['supervised']
   groups.append(dict(dataset=ds,group=g,count=n,DIV2K=f['model'],Q_selected=sel,raw_mse_min=best,psnr_max=top,
    Q_mse_hit=sel==best,Q_psnr_hit=sel==top,full_rank_match=q==m,
    Q_spearman=1-sum((m.index(t)-j)**2 for j,t in enumerate(q))/120,
    DIV2K_PSNR=f['psnr_db'],DIV2K_SSIM=f['ssim'],Q_PSNR=v['psnr_db'],Q_SSIM=v['ssim'],
    supervised_PSNR=s['psnr_db'],supervised_SSIM=s['ssim'],Q_minus_sup_dB=v['psnr_db']-s['psnr_db'],
    Q_minus_sup_SSIM=v['ssim']-s['ssim'],Q_minus_DIV2K_dB=v['psnr_db']-f['psnr_db'],
    PSNR_gap_dB=values[top]['psnr_db']-v['psnr_db'],Q_raw_mse=v['raw_mse'],best_raw_mse=values[best]['raw_mse'],
    raw_mse_excess_pct=(v['raw_mse']/values[best]['raw_mse']-1)*100))
 assert len(records)==5520 and len(means)==120 and len(groups)==12
 save('independent_per_image.csv',records)
 save('independent_models.csv',means)
 save('independent_summary.csv',groups)
 lines=['# Independent evaluation, J=30','',
 'Fixed DIV2K selection is evaluated without retuning. External Q selects one of nine models per dataset and condition using only the new noisy observations. Clean metrics use the same external images after the Q choices were locked. Raw MSE is measured before clipping. PSNR and SSIM use the clipped mean prediction. Each dataset score is the arithmetic mean of its per-image values.','',
 '|Dataset|Group|Frozen scale|Q scale|Min MSE scale|Max PSNR scale|Frozen dB|Q dB|Q SSIM|Supervised dB|Gap to best dB|','|---|---|---|---|---|---|---|---|---|---|---|']
 for r in groups:
  lines.append('|{dataset}|{group}|{DIV2K}|{Q_selected}|{raw_mse_min}|{psnr_max}|{DIV2K_PSNR:.4f}|{Q_PSNR:.4f}|{Q_SSIM:.4f}|{supervised_PSNR:.4f}|{PSNR_gap_dB:.4f}|'.format(**r))
 for ds in ('Kodak24','CBSD68'):
  rows=[r for r in groups if r['dataset']==ds]
  lines.append('');lines.append(f"{ds} — Q raw MSE hits {sum(r['Q_mse_hit'] for r in rows)}/6, clipped PSNR hits {sum(r['Q_psnr_hit'] for r in rows)}/6. Mean PSNR for frozen, Q, supervised (dB) "+', '.join(f"{statistics.mean(r[k] for r in rows):.4f}" for k in ('DIV2K_PSNR','Q_PSNR','supervised_PSNR')))
 Path('independent_report.md').write_text('\n'.join(lines)+'\n')
 print('\n'.join(lines),flush=True)
 files=sorted(p for p in Path('.').glob('*') if p.suffix in ['.py','.csv','.json','.md','.log'] and not p.name.startswith('summary.log'))+sorted(Path('metrics').glob('*.json'))+sorted(Path('scores').glob('*.json'))
 with zipfile.ZipFile('results.tmp','w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p)
 os.replace('results.tmp','independent_results.zip')
 print('verified',sha(Path('independent_results.zip').read_bytes()),flush=True)
if __name__=='__main__':
 if '--wait' in sys.argv:
  for _ in range(1440):
   if len(list(Path('metrics').glob('*.json')))==120:break
   time.sleep(10)
 summary()
