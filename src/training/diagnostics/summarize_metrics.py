"""Derive descriptive report numbers from the completed locked diagnostic only."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True
for k in ['TEMP','TMP','XDG_CACHE_HOME','MPLCONFIGDIR']:
 p=ROOT/'runtime'/'report';p.mkdir(parents=True,exist_ok=True);os.environ[k]=str(p)
import pandas as pd,numpy as np
d=pd.read_csv(ROOT/'results/all_diagnostic_metrics.csv',dtype={'combination':str})
assert json.loads((ROOT/'results/RUN_STATUS.json').read_text())['status']=='COMPLETE'
m=d[d.combination.eq('macro7')].copy()
METRICS=['AUPRC','classification_BCE','Brier']
def summary(f):
 assert f.seed.nunique()==5 and len(f)==5
 return {k:dict(mean=float(f[k].mean()),sample_sd=float(f[k].std(ddof=1))) for k in METRICS}
main=m[m.record_origin.eq('new_one_epoch_diagnostic')]
probe=m[m.record_origin.eq('new_fixed_probe')]
old=m[m.record_origin.eq('old_checkpoint_new_train_validation_evaluation')]
out={'main_nodes':{},'probe_fixed50':{},'probe_best':{},'endpoints':{},'main_observed_peak_nodes':[],'probe_seeds':[],'old_epochs':[],'cohort':{}}
for n in sorted(main.completed_batches.unique().astype(int)):
 out['main_nodes'][str(n)]={s:summary(main[main.completed_batches.eq(n)&main.split.eq(s)]) for s in ['train','validation']}
for s in ['train','validation']:
 out['probe_fixed50'][s]=summary(probe[probe.epoch.eq(50)&probe.split.eq(s)])
 out['endpoints'][s]={name:summary(old[old.node.eq(name)&old.split.eq(s)]) for name in ['best','last']}
bestframes=[]
for seed in sorted(m.seed.unique()):
 label=f'seed{seed-20260903:02}'
 pstatus=json.loads((ROOT/f'runs/linear_probe/{label}/status.json').read_text())
 best=probe[probe.seed.eq(seed)&probe.epoch.eq(pstatus['best_epoch'])]
 bestframes.append(best)
 peak=main[main.seed.eq(seed)&main.split.eq('validation')].sort_values(['AUPRC','Brier'],ascending=[False,True]).iloc[0]
 out['main_observed_peak_nodes'].append(dict(seed=int(seed),completed_batches=int(peak.completed_batches),AUPRC=float(peak.AUPRC)))
 pseed=dict(seed=int(seed),best_epoch=int(pstatus['best_epoch']))
 for name,ep in [('best',pstatus['best_epoch']),('last',50),('epoch45',45)]:
  for s in ['train','validation']:
   r=probe[probe.seed.eq(seed)&probe.epoch.eq(ep)&probe.split.eq(s)].iloc[0]
   pseed[name+'_'+s]={k:float(r[k]) for k in METRICS}
 # Actual late training loss slope; never equated to mathematical convergence.
 hist=json.loads((ROOT/f'runs/linear_probe/{label}/history.json').read_text())
 pseed['final_lr']=hist[-1]['lr']
 pseed['last5_train_eval_BCE_change']=pseed['last_train']['classification_BCE']-pseed['epoch45_train']['classification_BCE']
 out['probe_seeds'].append(pseed)
 histold=json.loads((ROOT/f'old_records/{label}/history.json').read_text())
 out['old_epochs'].append(dict(seed=int(seed),last_epoch=histold[-1]['epoch'],best_epoch=int(old[old.seed.eq(seed)&old.node.eq('best')].iloc[0].original_epoch)))
best=pd.concat(bestframes,ignore_index=True)
for s in ['train','validation']:out['probe_best'][s]=summary(best[best.split.eq(s)])
for s in ['train','validation']:
 c=pd.read_parquet(ROOT/f'results/case_map_{s}.parquet')
 out['cohort'][s]=dict(admissions=len(c),patients=c.subject_id.nunique(),positives=int(c.hospital_expire_flag.sum()),prevalence=float(c.hospital_expire_flag.mean()))
out['late_paired_changes']=[]
for seed in sorted(main.seed.unique()):
 r={'seed':int(seed)}
 for s in ['train','validation']:
  a=main[main.seed.eq(seed)&main.split.eq(s)&main.completed_batches.eq(339)].iloc[0]
  b=old[old.seed.eq(seed)&old.split.eq(s)&old.node.eq('last')].iloc[0]
  for k in METRICS:r[s+'_'+k+'_last_minus_epoch1']=float(b[k]-a[k])
 out['late_paired_changes'].append(r)
# Original online targets remain separate quantities from eval scores.
online=[]
for seed in sorted(main.seed.unique()):
 label=f'seed{seed-20260903:02}';h=json.loads((ROOT/f'old_records/{label}/history.json').read_text())
 online.append(dict(seed=int(seed),first_BCE=h[0]['train_bce'],last_BCE=h[-1]['train_bce'],first_MSE=h[0]['consistency'],last_MSE=h[-1]['consistency']))
out['old_online_training_quantities']=online
(ROOT/'results/report_numbers.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))

