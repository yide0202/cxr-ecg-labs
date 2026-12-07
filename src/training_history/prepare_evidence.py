from pathlib import Path
import json,csv,hashlib,shutil,statistics
B=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT']);W=B/'_work/p109_20261104';D=Path(__import__('os').environ['TOPIC1_P109_ROOT']);F=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/mainline_retrain_v2')
E=W/'evidence';E.mkdir(exist_ok=True)
nums=json.loads((D/'results/report_numbers.json').read_text(encoding='utf-8'))
files=['reports/Topic1首轮学习过程诊断报告.docx','reports/Topic1首轮学习过程诊断报告.md','configs/diagnostic_plan.json','configs/DIAGNOSTIC_LOCK.json','configs/DIAGNOSTIC_LOCK.sha256','results/report_numbers.json','results/original_history_online_training_loss.csv','results/all_diagnostic_metrics.csv','results/diagnostic_metrics_five_seed_summary.csv','results/main_batch_losses.csv','results/old_best_last_and_first_epoch_end_train_validation.csv','results/replay_comparison_summary.json','results/replay_comparison_summary.csv','results/RUN_STATUS.json','results/data_scope_finalization.json','results/source_integrity_finalization.json','delivery_manifest.json','figures/figure_captions.json']
files += ['figures/'+p.name for p in (D/'figures').glob('*.pdf')]
manifest=[]
for rel in files:
 src=D/rel;dest=E/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
 manifest.append({'source':str(src),'copy':str(dest.relative_to(W)),'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'bytes':src.stat().st_size})
formal=[];hist=[]
for j in range(1,6):
 run=F/f'06_runs/proposed_runs/proposed_seed{j:02d}'; rows=json.loads((run/'history.json').read_text(encoding='utf-8'))
 for name in ['history.json','config.yaml','initialization.json']:
  a=run/name;b=D/f'old_records/seed{j:02d}'/name
  ha=hashlib.sha256(a.read_bytes()).hexdigest();hb=hashlib.sha256(b.read_bytes()).hexdigest();assert ha==hb
  formal.append({'path':str(a),'sha256':ha,'diagnostic_copy':str(b),'equal':True})
 hist.append((rows[0],rows[-1]))
for name in ['trainer.py','evaluator.py','consistency_loss.py','masked_transformer.py']:
 a=F/'src'/name;b=D/('source_snapshot/src' if name=='trainer.py' else 'src')/name
 ha=hashlib.sha256(a.read_bytes()).hexdigest();hb=hashlib.sha256(b.read_bytes()).hexdigest();assert ha==hb
 formal.append({'path':str(a),'sha256':ha,'diagnostic_copy':str(b),'equal':True})
# All new table cells derive from saved records, not manually transcribed values.
tloss=[['Seed','Epoch\nfirst / final','Classification BCE\nfirst / final','Consistency MSE\nfirst / final']]
for j,(first,last) in enumerate(hist,1):tloss.append([f'S{j}',f'{first["epoch"]} / {last["epoch"]}',f'{first["train_bce"]:.6f}\n{last["train_bce"]:.6f}',f'{first["consistency"]:.6f}\n{last["consistency"]:.6f}'])
metrics=['AUPRC','classification_BCE'];states=[]
for k,v in nums['main_nodes'].items():
 label='Initialization' if k=='0' else ('Epoch 1 end\n(339 batches)' if k=='339' else f'Batch {k}')
 states.append((label,v))
for label,key in [('Registered best','best'),('Registered final','last')]:states.append((label,{s:nums['endpoints'][s][key] for s in ['train','validation']}))
states += [('Linear probe\nfixed epoch 50',nums['probe_fixed50']),('Linear probe\nvalidation-selected',nums['probe_best'])]
tdiag=[['Model state','Train\nAUPRC','Validation\nAUPRC','Train\nBCE','Validation\nBCE']]
for label,data in states:
 row=[label]
 for metric in metrics:
  for split in ['train','validation']:
   v=data[split][metric];row.append(f'{v["mean"]:.4f}\n± {v["sample_sd"]:.4f}')
 tdiag.append(row)
(W/'new_tables.json').write_text(json.dumps({'Table S3 continued':tloss,'Table S7':tdiag},ensure_ascii=False,indent=2),encoding='utf-8')
(W/'source_manifest.json').write_text(json.dumps({'diagnostic_files_copied':manifest,'formal_sources_compared':formal,'new_training_in_this_revision':0,'source_files_modified':False,'copies_exclude_patient_level_predictions_and_records':True},ensure_ascii=False,indent=2),encoding='utf-8')
print('Evidence files copied',len(manifest),'formal source matches',len(formal));print(json.dumps(tloss,ensure_ascii=False))
