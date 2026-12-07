"""Gate-first read-only S05 dependency impact audit for new mounted-raw S02/S07.
No model import, dataset label parse, prediction recalculation, training or inference.
The prior FINAL_EXECUTION_MANIFEST is the authority for old result identities.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys,time,zipfile,xml.etree.ElementTree as ET
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1];OLD=R.parent
PLAN=R/'inventory/S05_DEPENDENCY_AUDIT_PLAN.json'
OUT=R/'inventory/S05_DEPENDENCY_IMPACT.json'

def require(x,message):
 if not x:raise RuntimeError(message)

def permitted(path):
 p=Path(path).resolve()
 require(not any(s.lower()=='test' for s in p.parts) and 'internal251' not in str(p).lower(),'Internal251 path blocked: '+str(p))
 return p

def read(path):return json.loads(permitted(path).read_text(encoding='utf-8-sig'))
def sha(path):
 h=hashlib.sha256()
 with permitted(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
  raw=os.fsdecode(args[0])
  if raw.lower() in ('nul',r'\\.\nul'):return
  p=Path(raw).resolve();mode=args[1] or '';flags=args[2] or 0
  writing=any(x in str(mode) for x in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
  if writing:require(p.is_relative_to(R),'Writes restricted to new root')
  else:permitted(p)
 elif event in ('os.remove','os.rename','os.rmdir','os.mkdir','os.utime','os.chmod'):
  for v in args[:2 if event=='os.rename' else 1]:
   if isinstance(v,(str,bytes,os.PathLike)):require(Path(os.fsdecode(v)).resolve().is_relative_to(R),'Mutation outside new root')

def verify(path,expected,rows,category):
 path=permitted(path);actual=sha(path)
 require(actual==expected,'Hash mismatch ['+category+']: '+str(path))
 rows.append({'path':str(path),'sha256':actual,'category':category})
 return actual

def run():
 sys.addaudithook(guard)
 # Mandatory first work: completion gates. No old-result verification before S07.
 gate_path=R/'s07/S07_COMPLETE.json';joint_path=R/'inventory/JOINT_VALIDATION_COMPLETE.json'
 require(gate_path.is_file(),'WAIT: expanded S07_COMPLETE gate is absent; S05 dependency audit not run')
 gate=read(gate_path);require(gate.get('status')=='COMPLETE','Expanded S07 not complete')
 require(gate.get('old418_3503_preserved') is True and gate.get('models_retrained')==0,'Expanded S07 changes prior experiment contract')
 require(gate.get('source_mainline_modified') is False and gate.get('internal251_access') is False,'Expanded S07 boundary failure')
 joint=read(joint_path);require(str(joint.get('status','')).startswith(('COMPLETE','PASS')),'Joint S04-S02-S03 not complete')
 plan=read(PLAN);require(sha(Path(__file__))==plan['audit_code_sha256'],'Prepared audit code changed')
 require(not OUT.exists(),'Completed dependency audit already exists; no overwrite')
 started=time.perf_counter();verified=[]
 verify(R/'s07/calibration/PARAMETER_LOCK.json',gate['parameter_lock_sha256'],verified,'new S07 completion dependency')
 verify(R/'s07/evaluation/EVALUATION_COMPLETE.json',gate['evaluation_receipt_sha256'],verified,'new S07 completion dependency')
 # Prior frozen final manifest pins every old S05 artifact; values are not parsed.
 manifest_path=OLD/'FINAL_EXECUTION_MANIFEST.json'
 verify(manifest_path,plan['prior_final_manifest_sha256'],verified,'old final authority')
 m=read(manifest_path);selected=[]
 for entry in m['artifacts']:
  rel=str(entry['path']).replace('\\','/')
  if rel.startswith('s05/') or rel in plan['old_code_relative_paths']:
   p=OLD/entry['path'];require(p.resolve().is_relative_to(OLD) and not p.resolve().is_relative_to(R),'Unexpected prior artifact scope')
   verify(p,entry['sha256'],verified,'old S05 result/code preserved');selected.append(rel)
 require(sum(x.startswith('s05/') for x in selected)==plan['old_s05_artifact_count'],'Old S05 artifact set differs')
 # Check external frozen input identities referenced by the historical training lock.
 tlp=OLD/'s05/config/W2_TRAINING_LOCK.json';tl=read(tlp)
 seeds=list(range(20260904,20260909));codes=['001','010','100','011','101','110','111']
 require(tl['seeds']==seeds and tl['planned_training_runs']==5 and tl['maximum_epochs_per_seed']==50,'W2 fixed run budget differs')
 require(tl['teacher_used'] is False and tl['train5416_validation418_only'] is True,'W2 training scope differs')
 for seed in seeds:
  require(set(tl['data'][str(seed)])=={'train','validation'},'Unexpected W2 data split')
  require(tl['data'][str(seed)]['train']['rows']==5416 and tl['data'][str(seed)]['validation']['rows']==418,'W2 case counts differ')
 for entry in tl['input_files']:
  verify(entry['path'],entry['sha256'],verified,'old frozen W2 train/validation input')
 configs=[]
 for entry in tl['configs']:
  verify(entry['path'],entry['sha256'],verified,'old W2 config');cfg=read(entry['path']);base=cfg['formal_base_config']
  require(cfg['teacher_loaded'] is False and cfg['fresh_random_initialization'] is True and cfg['mask_distribution']=='full50','W2 recipe changed')
  require(base['batch_size']==16 and base['precision']=='float32' and base['optimizer']=='Adam' and base['lr']==1e-4 and base['weight_decay']==0,'W2 optimizer differs')
  require(base['max_epochs']==50 and base['patience']==15 and base['scheduler_mode']=='max' and base['scheduler_factor']==.5 and base['scheduler_patience']==10,'W2 budget/scheduler differs')
  require(base['lambda_cons']==0 and base['pos_weight']==1 and base['gradient_clip']==1,'W2 objective differs')
  require(cfg['validation_combinations']==codes and cfg['selection']=='macro7 AUPRC max, exact tie Brier min','W2 selection rule differs')
  configs.append({'seed':cfg['seed'],'path':entry['path'],'sha256':entry['sha256'],'initial_state_sha256':cfg['expected_formal_initial_state_sha256']})
 require(len(tl['schedule'])==250,'Prelocked mask/order schedule not250 epochs')
 for e in tl['schedule']:
  verify(e['mask_path'],e['mask_file_sha256'],verified,'old training mask')
  verify(e['order_path'],e['order_file_sha256'],verified,'old training shuffle')
  require(sum(e['counts'])==5416 and e['counts'][-1]==2708,'Full50 per-epoch composition differs')
 w=read(OLD/'s05/W2_ALL5_FROZEN.json');require(w['status']=='FROZEN' and w['only_train_validation'] is True,'W2 completion state differs')
 require(w['training_lock_sha256']==sha(tlp) and sorted(x['seed'] for x in w['runs'])==seeds,'W2 run identity differs')
 for e in w['runs']:
  require(e['status']=='COMPLETE' and e['teacher_loaded'] is False and e['only_train_validation'] is True,'W2 fit receipt incomplete')
  verify(e['checkpoint'],e['best_checkpoint_sha256'],verified,'old W2 checkpoint')
 evalplan=read(OLD/'s05/config/S05_EVALUATION_LOCK.json');inf=read(OLD/'s05/evaluation/INFERENCE_COMPLETE.json')
 require(evalplan['no_calibration'] is True and evalplan['no_fit_using_evaluation_data'] is True,'Old S05 calibration contract changed')
 require(inf['status']=='COMPLETE' and (inf['admissions'],inf['patients'],inf['deaths'])==(3503,3295,207),'Old S05 cohort receipt changed')
 require(inf['seeds']==seeds and inf['combinations']==codes and inf['W2_frozen_lock_sha256']==sha(OLD/'s05/W2_ALL5_FROZEN.json'),'Old inference checkpoint binding differs')
 require(inf['cohort_path']==str(Path(r'E:\new topic1\supplementary_validation_cxr_early_v1\data\cohort.parquet')),'Old S05 population replaced')
 verify(inf['cohort_path'],inf['cohort_sha256'],verified,'old3503 cohort bytes unchanged')
 for e in inf['files']:verify(e['path'],e['sha256'],verified,'old raw sigmoid prediction unchanged')
 formal=Path(r'E:\new topic1\mainline_retrain_v2');flp=formal/'FINAL_MAINLINE_RETRAIN_V2_LOCK.json'
 verify(flp,plan['formal_model_lock_sha256'],verified,'formal model identity authority')
 formal_lock=read(flp)
 for e in formal_lock['runs']:
  if e['config']['candidate_id'] in ['weighted_fusion','proposed','proposed_no_consistency']:
   verify(formal/e['checkpoint'],e['checkpoint_sha256'],verified,'original formal fusion checkpoint')
 source_identity=R/'inventory/FROZEN_ENCODER_IDENTITIES.json'
 verify(source_identity,plan['encoder_identity_receipt_sha256'],verified,'encoder identity registration')
 for e in read(source_identity)['rows']:verify(e['path'],e['registered_sha256'],verified,'original frozen C2/E0/Labs encoder')
 training_audit=read(OLD/'s05/evaluation/RESULT_VERIFICATION.json')
 require(training_audit['status']=='PASS' and all(e['all_epoch_mask_and_shuffle_match'] for e in training_audit['training_audit']),'Original executed mask/shuffle verification missing')
 stats=read(OLD/'s05/evaluation/statistics/STATISTICS_COMPLETE.json')
 require(stats['status']=='COMPLETE' and stats['bootstrap_replicates']==2000 and stats['shared_draws_exactly_match_original'] is True,'Old paired statistics incomplete')
 pressure=read(OLD/'s05/pressure/PRESSURE_COMPLETE.json');pp=read(OLD/'s05/pressure/PRESSURE_PLAN_LOCK_v3.json')
 require(pressure['status']=='COMPLETE' and pressure['admissions']==3503 and pressure['metric_tasks']==1650 and pressure['new_mask_generations']==0,'Old pressure execution scope differs')
 require(pp['model_seeds']==seeds and pp['mask_seeds']==[20260904,*range(1001,1011)] and pp['rates']==[.1,.3,.5,.7,.9],'Old stress allocation rules changed')
 for e in pp['immutable_sources']:verify(e['path'],e['sha256'],verified,'old pressure allocation/input unchanged')
 efficiency=read(OLD/'s05/efficiency/EFFICIENCY_COMPLETE.json');ep=read(OLD/'s05/efficiency/EFFICIENCY_PLAN_v2.json')
 require(efficiency['status']=='COMPLETE' and efficiency['benchmarks_use_train_inputs_only'] is True and efficiency['source_unchanged'] is True,'Old efficiency complete receipt differs')
 require(ep['inputs']=='first16 original train preprocessed records, no label loaded' and ep['measurements']==112,'Efficiency input depends on another population')
 expansion=read(R/'config/EXPANSION_PROTOCOL_LOCK.json')
 require(expansion['new_model_training']==0,'Expansion has unexpected model retraining')
 require('preserve' in expansion['S05']['evaluation'] and 'do not refit' in expansion['S05']['training'],'Expansion S05 contract differs')
 # Direct code evidence: raw expit outputs, no calibration operation before old result write.
 source=(OLD/'code/infer_s05_weighted.py').read_text(encoding='utf-8-sig')
 require("f['probability']=expit(z.astype(np.float64))" in source,'Old raw probability implementation changed')
 for evidence in plan['code_evidence']:
  src=Path(evidence['path']).read_text(encoding='utf-8-sig')
  require(evidence['needle'] in src,'Recorded source evidence missing: '+evidence['path'])
 result={'status':'COMPLETE','scope':'New mounted-raw S02/S07 dependency audit only; old S05 scientific results preserved',
  'new_S07_gate':{'path':str(gate_path),'sha256':sha(gate_path),'joint_path':str(joint_path),'joint_sha256':sha(joint_path)},
  'audit_plan_sha256':sha(PLAN),'audit_code_sha256':sha(Path(__file__)),
  'manual_evidence':plan['manual_evidence'],'code_evidence':plan['code_evidence'],
  'new_cohort_replaces_old3503_controlled_deletion':False,
  'new_calibration_applied_to_old_S05':False,
  'calibration_independence_evidence':'Original evaluation lock no_calibration=true; old inference writes expit(raw logit); all old prediction/result bytes match prior frozen final manifest; new S07 is written only within new root.',
  'W2_training_unchanged':{'training_admissions':5416,'validation_admissions':418,'seeds':seeds,'teacher':False,'distribution':'full50',
     'fixed_configs':configs,'prelocked_mask_epochs':250,'existing_mask_matches':tl['existing_mask_matches'],'all_actual_epoch_shuffle_checks_pass':True,
     'actual_original_fits':len(w['runs']),'actual_original_epochs':sum(e['epochs'] for e in w['runs']),
     'actual_original_epoch_train_validation_seconds':sum(e['training_seconds'] for e in w['runs']),
     'time_scope':'Sum of original logged epoch train+validation duration; not entire process wall clock'},
  'old_scopes_unchanged':{'W1_W2_comparison':'Original3503/3295/207 controlled seven-combination deletion, raw probabilities',
     'pressure':'Same3503,11saved mask seeds,5rates,5model seeds,1650metric tasks',
     'efficiency':'Original train first16,seed20260904,112settings,no label or new cohort dependency'},
  'additional_runs_required':False,
  'additional_runs_evidence':{'W2':'No input/recipe/checkpoint changes and no dependency on new S02 calibration/evaluation cases',
     'W1_W2_statistics':'Manual preserves old3503 controlled removal; all original results and paired bootstrap unchanged',
     'pressure':'Manual fixes original3503 and saved mask allocations, not the expanded actual-missing cohort',
     'efficiency':'Frozen network identities and benchmark train input unchanged; new population/calibrator not benchmarked'},
  'new_training_runs':0,'new_model_inference_runs':0,'new_metric_or_bootstrap_runs':0,
  'preserved_result_references':plan['result_references'],
  'verified_files':verified,'old_s05_artifacts_verified':sum(x.startswith('s05/') for x in selected),
  'old_files_written':0,'internal251_access':False,'dataset_or_prediction_contents_parsed':False,
  'elapsed_seconds':time.perf_counter()-started}
 with OUT.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
 print(json.dumps({'status':'COMPLETE','report':str(OUT),'additional_runs_required':False,'old_s05_artifacts_verified':result['old_s05_artifacts_verified']},ensure_ascii=False))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--after-s07',action='store_true',required=True);ap.parse_args();run()
