"""Final immutable index for completed manual execution; no scientific computation."""
from pathlib import Path
import json,hashlib,datetime
D=Path(r'C:\Users\bjyid\Desktop\Topic1投稿\topic1_final')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
receipts=[
 's04_s02_s03/JOINT_VALIDATION_COMPLETE.json',
 's04_s02_s03/JOINT_STATISTICS_VERIFICATION.json',
 's07/S07_COMPLETE.json','s07/S07_NUMERIC_VERIFICATION.json',
 's05/W2_ALL5_FROZEN.json','s05/evaluation/INFERENCE_COMPLETE.json',
 's05/evaluation/RESULT_VERIFICATION.json',
 's05/pressure/PRESSURE_COMPLETE.json','s05/pressure/PRESSURE_VERIFICATION.json',
 's05/efficiency/EFFICIENCY_COMPLETE.json','s05/efficiency/EFFICIENCY_VERIFICATION.json',
 'inventory/FIXED24_PATIENT_SEPARATION.json','inventory/ORIGINAL_FILES_UNCHANGED.json']
registered=[]
for rel in receipts:
 p=D/rel;obj=json.loads(p.read_text(encoding='utf-8-sig'))
 assert obj['status'] in ['PASS','COMPLETE','FROZEN'],(rel,obj['status'])
 registered.append(dict(file=str(p),sha256=sha(p),status=obj['status']))
report=D/'reports/Topic1_拒稿风险问题补充运行结果报告.docx'
assert report.exists()
files=[]
for sub in ['code','config','inventory','logs','s04_s02_s03','s07','s05']:
 for p in (D/sub).rglob('*'):
  if p.is_file() and not any(part in ['__pycache__','runtime','torch','matplotlib','cuda'] for part in p.relative_to(D/sub).parts[:-1]):
   files.append(dict(path=str(p.relative_to(D)),bytes=p.stat().st_size,sha256=sha(p)))
manifest=dict(status='COMPLETE_WITH_MANUAL_4345_FALLBACK',date='2026-12-01',
 scope='S04-S02-S03 joint validation, then S07, then both S05 blocks; no paper edits',
 source_manual=dict(path=str(D/'Topic 1  拒稿风险问题修改手册.docx'),sha256=sha(D/'Topic 1  拒稿风险问题修改手册.docx')),
 boundaries=dict(mainline_read_only=True,internal251_labels_predictions_metrics_read=False,paper_modified=False),
 limitations=['No broader never-exposed natural-missingness cohort established; manual4345 fallback used.',
 'No new independent24h calibration cohort established;418 development calibration and previously exposed3503 evaluation.',
 'Imaging/ECG acquisition time remains availability proxy; actual report release time not supplied.',
 'At fixed24h only28 incomplete records and zero deaths; their AP/AUC not estimable.',
 'One of70000 calibration bootstrap fits failed beta>0 criterion; retained as invalid, not replaced.'],
 actual_runs=dict(new_neural_fits=5,new_neural_epochs=95,new_point_calibration_fits=35,new_bootstrap_calibration_fits=70000,
 pressure_model_seed_allocation_rate_tasks=1650,pressure_case_predictions=5779950,
 efficiency_settings=112,efficiency_timed_forwards=11200,efficiency_warmups=2240),
 receipts=registered,report=dict(path=str(report),sha256=sha(report),bytes=report.stat().st_size),
 artifact_count=len(files),artifacts=files,
 source_file_invariance='22647 inventoried originals size+mtime unchanged; used scientific code, checkpoints and data SHA verified in stage receipts',
 temporary_render_files_excluded=True)
p=D/'FINAL_EXECUTION_MANIFEST.json';assert not p.exists()
p.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
p.with_suffix('.sha256').write_text(sha(p)+'  '+p.name+'\n',encoding='utf-8')
print(json.dumps({'status':manifest['status'],'artifacts':len(files),'report_sha256':sha(report)},ensure_ascii=False))

