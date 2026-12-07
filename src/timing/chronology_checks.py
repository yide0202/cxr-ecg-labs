import json,csv,hashlib,datetime,math
from pathlib import Path
M=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/mainline_retrain_v2')
S=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/supplementary_validation_cxr_early_v1')
C=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/_work/seminar_revision_20261007/capacity')
U=Path(__import__('os').environ['TOPIC1_EXPERIMENTS_ROOT'] + '/u12_sampling_teacher_sensitivity_v1')
W=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/_work/time_alignment_20261026')
OLD=__import__('os').environ['TOPIC1_LEGACY_SOURCE_ROOT'].replace('\\','/').rstrip('/')
manifest={};checks=[];rows=[]
def resolve(p):
 s=str(p);normalized=s.replace('\\','/')
 if normalized.lower()==OLD.lower() or normalized.lower().startswith(OLD.lower()+'/'):s=str(Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])/normalized[len(OLD):].lstrip('/'))
 return Path(s)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def evidence(p,role=None,timestamp=None):
 p=resolve(p);key=str(p)
 if key not in manifest:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
  st=p.stat()
  manifest[key]={'path':key,'sha256':h.hexdigest(),'size_bytes':st.st_size,'observed_mtime_utc':datetime.datetime.fromtimestamp(st.st_mtime,datetime.timezone.utc).isoformat(),'mtime_use':'Filesystem metadata only; NOT used to infer the historical event time.','roles':[],'content_timestamp_evidence':[]}
 if role and role not in manifest[key]['roles']:manifest[key]['roles'].append(role)
 if timestamp and timestamp not in manifest[key]['content_timestamp_evidence']:manifest[key]['content_timestamp_evidence'].append(timestamp)
 return manifest[key]['sha256']
def check(label,actual,expected,path,field):
 checks.append({'check':label,'pass':actual==expected,'actual':actual,'expected':expected,'reference_path':str(resolve(path)),'reference_field':field})
def bind(label,path,expected,reference,field):
 actual=evidence(path,label);check(label,actual,expected,reference,field);return actual

def event(id,time,precision,scope,event,refs,field,change,note='',end=''):
 rows.append({'event_id':id,'time_start_as_recorded':time,'time_end_as_recorded':end,'time_precision':precision,'time_basis':field,'scope':scope,'event':event,'evidence':'; '.join(str(resolve(x)) for x in refs),'evidence_sha256':'; '.join(evidence(x) for x in refs),'main_model_changed':change,'qualification':note})
prp=M/'05_configs/preregistration_lock.json';pr=read(prp);prh=evidence(prp,'fixed-data and model-plan preregistration',{'field':'created','value':pr['created']})
flp=M/'FINAL_MAINLINE_RETRAIN_V2_LOCK.json';fl=read(flp);flh=evidence(flp,'final mainline lock',{'field':'created','value':fl['created']})
# Bind finalized input registry, processed split manifests, planned hyperparameters and all five primary configs.
for rel in ['01_inventory/input_registry.json','03_processed/train/manifest.json','03_processed/validation/manifest.json','05_configs/fixed_finalfit_plan.json']+[f'05_configs/runs/proposed_seed{i:02}.json' for i in range(1,6)]:
 bind('preregistered '+rel,M/rel,pr['files'][rel],prp,'files.'+rel)
for split in ['train','validation']:
 mp=M/f'03_processed/{split}/manifest.json';mm=read(mp)
 # Files are bound by this preregistered manifest; verify cohort only (no patient identifiers output).
 for rel,expected in mm['files'].items():
  if 'cohort' in rel:
   candidate=Path(rel)
   if not candidate.is_absolute():candidate=mp.parent/candidate
   bind(split+' cohort binding',candidate,expected,mp,'files.'+rel)
event('01_split_fixed',pr['created'],'second; upper bound for split decision','mainline','Finalized split manifests and input registry bound to preregistration',[prp,M/'01_inventory/input_registry.json',M/'03_processed/train/manifest.json',M/'03_processed/validation/manifest.json'],'preregistration.created; files hashes','not applicable','Original split-decision instant is not separately logged; finalized split binding is demonstrable by this timestamp.')
event('02_model_plan',pr['created'],'second','mainline','Architecture, hyperparameters, seeds and validation selection rule preregistered',[prp,M/'05_configs/fixed_finalfit_plan.json'],'created; files hashes','primary specified','The fixed configuration is dated by its preregistration binding, not by filesystem mtime.')
smpl=S/'MODEL_LOCK.json';smp=read(smpl);smh=evidence(smpl,'supplementary model bindings')
udpl=U/'SENSITIVITY_MODEL_LOCK.json';ud=read(udpl);udh=evidence(udpl,'later sensitivity lock and baseline bindings')
primary=[]
for i in range(1,6):
 rid=f'proposed_seed{i:02}';rr=next(r for r in fl['runs'] if r['run_id']==rid);rp=M/rr['run_manifest'];rm=read(rp);cp=M/rr['checkpoint'];h=evidence(cp,'selected primary checkpoint')
 evidence(rp,'training start and completion',{'field':'started','value':rm['started']});evidence(rp,timestamp={'field':'completed','value':rm['completed']})
 for lab,expected,ref,field in [('final mainline lock',rr['checkpoint_sha256'],flp,'runs.'+rid+'.checkpoint_sha256'),('own run manifest',rm['artifacts']['best.ckpt'],rp,'artifacts.best.ckpt'),('supplementary model lock',smp['bindings'][rid]['sha256'],smpl,'bindings.'+rid+'.sha256'),('U12 baseline binding',next(r['checkpoint_sha256'] for r in ud['baseline_runs'] if r['run_id']==rid),udpl,'baseline_runs.'+rid+'.checkpoint_sha256')]:check(rid+' matches '+lab,h,expected,ref,field)
 bind(rid+' manifest matches final lock',rp,rr['run_manifest_sha256'],flp,'runs.'+rid+'.run_manifest_sha256')
 check(rid+' preregistration binding',rm['lock_sha256'],prh,rp,'lock_sha256')
 primary.append({'run_id':rid,'seed':rm['seed'],'started':rm['started'],'completed':rm['completed'],'best_epoch':rm['best_epoch'],'checkpoint_path':str(cp),'checkpoint_sha256':h,'config_path':str(M/f'05_configs/runs/{rid}.json'),'config_sha256':evidence(M/f'05_configs/runs/{rid}.json')})
 event('03_'+rid,rm['started'],'second; saved checkpoint exists by completion','mainline','Fit primary model; validation-selected checkpoint exists by completed time',[rp,cp,M/f'05_configs/runs/{rid}.json'],'run_manifest.started/completed; artifacts.best.ckpt','primary fit',f'Seed {rm["seed"]}; selected epoch {rm["best_epoch"]}. Exact clock time of best.ckpt write is not separately recorded.',rm['completed'])
event('04_mainline_final_lock',fl['created'],'second','mainline','Freeze completed mainline runs and selected checkpoints',[flp],'created; runs checkpoint and manifest hashes','primary frozen')
check('supplementary lock binds same primary lock',smp['original_model_lock_sha256'],flh,smpl,'original_model_lock_sha256')
sdp=S/'DATA_LOCK.json';sd=read(sdp);sdh=evidence(sdp,'supplementary cohort freeze')
check('supplementary model lock binds data lock',smp['data_lock_sha256'],sdh,smpl,'data_lock_sha256')
cohort=S/'data/cohort.parquet';coh=evidence(cohort,'same supplementary cohort used in subsequent analyses')
check('supplementary cohort matches data lock',coh,sd['data_files']['data/cohort.parquet'],sdp,'data_files.data/cohort.parquet')
logp=S/'progress.jsonl';log=[json.loads(x) for x in logp.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def slog(phase,method=None):return next((i,r) for i,r in enumerate(log,1) if r['phase']==phase and (method is None or r.get('method')==method))
for id,phase,method,desc in [('05_supp_data','data_frozen',None,'Supplementary cohort frozen'),('06_first_pred','predictions_complete',None,'First recorded supplementary predictions (any comparator)'),('07_first_primary_pred','predictions_complete','proposed','First recorded primary-model supplementary predictions'),('08_first_bootstrap','bootstrap',None,'First logged completed bootstrap batch'),('09_supp_results','supplementary_validation_complete',None,'Supplementary analysis complete')]:
 line,r=slog(phase,method);evidence(logp,'timestamped supplementary progress',{'line':line,'field':'time','value':r['time'],'phase':phase,'method':method})
 event(id,r['time'],'second; recorded event','supplementary',desc,[logp,sdp if phase=='data_frozen' else smpl],f'progress.jsonl line {line}.time','no','Computation/progress timestamp; does not identify the first human reading of results.' if phase!='data_frozen' else '')
for name in ['INFERENCE_COMPLETE.json','RESULTS_COMPLETE.json','statistics_report.py','results/metrics_each_seed.csv']:
 evidence(S/name,'supplementary inference/statistics provenance')
sic=read(S/'INFERENCE_COMPLETE.json');check('supp inference uses locked models',sic['model_lock_sha256'],smh,S/'INFERENCE_COMPLETE.json','model_lock_sha256')
# Capacity diagnostic: preserve honest date-only precision. Original model metrics are reused, not refitted.
cpp=C/'protocol_lock.json';cp=read(cpp);cph=evidence(cpp,'dated capacity protocol',{'field':'date','value':cp['date'],'precision':'date only'})
ctp=C/'TRAINING_COMPLETE.json';ct=read(ctp);cth=evidence(ctp,'all five lightweight checkpoints selected')
cep=C/'EVALUATION_LOCK.json';ce=read(cep);ceh=evidence(cep,'capacity evaluation checkpoint lock')
check('capacity evaluation binds training completion',ce['training_lock_sha256'],cth,cep,'training_lock_sha256')
for r in ct['runs']:
 label=f'seed{r["seed"]-20260903:02}';cpoint=C/label/'best.ckpt';h=evidence(cpoint,'lightweight diagnostic checkpoint')
 check(label+' capacity checkpoint matches training completion',h,r['checkpoint_sha256'],ctp,'runs.'+str(r['seed'])+'.checkpoint_sha256')
 check(label+' capacity checkpoint matches evaluation lock',h,ce['checkpoints'][str(r['seed'])],cep,'checkpoints.'+str(r['seed']))
 for file in ['config.json','COMPLETE.json']:evidence(C/label/file,'capacity diagnostic configuration and completion')
for file in ['evaluate_capacity.py','train_capacity.py','COMPLETE.json','source_stats.json','original_checkpoint_replay.json','supplementary_metrics.csv','training_comparison.csv']:evidence(C/file,'capacity diagnostic provenance')
orig=list(csv.DictReader((S/'results/metrics_each_seed.csv').open(encoding='utf-8-sig')))
old={(r['seed'],r['condition'].replace('combination_','')):r for r in orig if r['method']=='proposed' and r['condition'].startswith('combination_')}
current=[r for r in csv.DictReader((C/'supplementary_metrics.csv').open(encoding='utf-8-sig')) if r['capacity']=='current' and r['condition'] in ['001','010','100','011','101','110','111']]
check('capacity current-metric rows count',len(current),35,C/'supplementary_metrics.csv','capacity=current, seven conditions x five seeds')
maxdiff=max(abs(float(r[k])-float(old[(r['seed'],r['condition'])][k])) for r in current for k in ['AUPRC','AUROC','Brier'])
checks.append({'check':'capacity current-model metrics reproduce original supplementary metrics','pass':maxdiff<1e-12,'maximum_absolute_difference':maxdiff,'compared_rows':len(current),'metrics':['AUPRC','AUROC','Brier'],'reference_path':str(S/'results/metrics_each_seed.csv')})
event('10_capacity',cp['date'],'protocol date only; completion clock not retained','post-validation diagnostic','Fixed lightweight capacity diagnostic; five checkpoints locked before same-cohort evaluation',[cpp,ctp,cep,C/'evaluate_capacity.py',C/'supplementary_metrics.csv'],'protocol_lock.date; hash chain and evaluator source sequence','no','Exact training/evaluation wall-clock times are not available in content records. Current-model metric rows match the original supplementary outputs. Source_stats stores size/mtime, not cryptographic hashes, so it is not claimed to prove checkpoint identity.')
# U12 dates from access audit; validate sensitivity plan, all 15 checkpoints and baseline hash links.
upp=U/'05_configs/SENSITIVITY_PREREGISTRATION.json';up=read(upp);uph=evidence(upp,'sensitivity preregistration')
planp=U/'05_configs/sensitivity_plan.json';planh=evidence(planp,'sensitivity plan')
check('U12 plan matches preregistration',planh,up['plan_sha256'],upp,'plan_sha256')
check('U12 prereg binds original mainline',up['formal_mainline_lock_sha256'],flh,upp,'formal_mainline_lock_sha256')
check('U12 lock binds original mainline',ud['formal_mainline_lock_sha256'],flh,udpl,'formal_mainline_lock_sha256')
check('U12 lock binds sensitivity plan',ud['plan_sha256'],planh,udpl,'plan_sha256')
check('U12 lock binds preregistration',ud['preregistration_sha256'],uph,udpl,'preregistration_sha256')
for r in ud['runs']:
 cppath=resolve(r['checkpoint']);h=evidence(cppath,'sensitivity diagnostic checkpoint');check(r['run_id']+' checkpoint matches sensitivity lock',h,r['checkpoint_sha256'],udpl,'runs.'+r['run_id']+'.checkpoint_sha256')
 rp=cppath.parent/'run_manifest.json';rm=read(rp);bind(r['run_id']+' manifest matches sensitivity lock',rp,r['run_manifest_sha256'],udpl,'runs.'+r['run_id']+'.run_manifest_sha256')
 evidence(rp,timestamp={'field':'completed','value':rm['completed']})
 cfgp=resolve(r['checkpoint']).parent/'config.json'
 if cfgp.exists():bind(r['run_id']+' saved config matches run manifest',cfgp,rm['artifacts']['config.json'],rp,'artifacts.config.json')
ua=U/'01_inventory/access_audit.jsonl';ul=[json.loads(x) for x in ua.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
for id,evt,desc in [('11_u12_preflight','preflight_pass','Sensitivity preregistration/preflight passed before new runs'),('12_u12_lock','model_lock_complete','All 15 sensitivity checkpoints frozen'),('13_u12_inference','supplementary_inference_complete','Same-cohort sensitivity inference complete'),('14_u12_analysis','analysis_complete','Sensitivity analysis complete')]:
 ix,r=next((i,r) for i,r in enumerate(ul,1) if r['event']==evt);evidence(ua,'timestamped sensitivity access audit',{'line':ix,'field':'time','value':r['time'],'event':evt})
 event(id,r['time'],'second; recorded event','post-validation sensitivity',desc,[ua,upp if evt=='preflight_pass' else udpl],f'access_audit.jsonl line {ix}.time','no','Additional diagnostic results did not replace the five registered primary checkpoint files; their hashes match both original and later bindings.')
ui=U/'SUPPLEMENTARY_INFERENCE_COMPLETE.json';uic=read(ui);evidence(ui,'same cohort and frozen sensitivity inference')
check('U12 supplementary cohort unchanged',uic['cohort_sha256'],coh,ui,'cohort_sha256');check('U12 inference binds sensitivity lock',uic['model_lock_sha256'],udh,ui,'model_lock_sha256')
urp=U/'RESULTS_COMPLETE.json';evidence(urp,'sensitivity results completion')

# Second-pass checks: saved predictions themselves bind every combination to the same primary checkpoint.
for p in primary:
 pp=S/'predictions'/str(p['seed'])/'proposed'/'manifest.json';pm=read(pp);evidence(pp,'prediction-output provenance')
 check(p['run_id']+' prediction manifest model lock',pm['model_lock_sha256'],smh,pp,'model_lock_sha256')
 for combination in ['001','010','100','011','101','110','111']:
  check(p['run_id']+' output binding '+combination,pm['bindings'][combination],p['checkpoint_sha256'],pp,'bindings.'+combination)
 bind(p['run_id']+' saved prediction file',pp.parent/'logits.npz',pm['file_sha256'],pp,'file_sha256')
 rr=next(r for r in fl['runs'] if r['run_id']==p['run_id'])
 check(p['run_id']+' locked configuration equals preregistered configuration',rr['config'],read(p['config_path']),flp,'runs.'+p['run_id']+'.config')
# Preserve implementation-change records as records, without mistaking their text for timestamped proof.
for rel in ['refine-logs/implementation_record.md','refine-logs/post_core_preparation_record.md']:
 evidence(M/rel,'retained implementation/modification narrative; no precise timestamp inferred')
mapath=M/'01_inventory/access_audit.jsonl';mal=[json.loads(x) for x in mapath.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
ix,male=next((i,r) for i,r in enumerate(mal,1) if r['event']=='final_model_lock_created')
evidence(mapath,'corroborating mainline final-lock timestamp',{'line':ix,'field':'time','value':male['time'],'event':male['event']})
check('mainline final-lock content and access audit time agree',fl['created'],male['time'],mapath,f'line {ix}.time')
for r in ud['runs']:
 cfgp=resolve(r['checkpoint']).parent/'config.json'
 if cfgp.exists():check(r['run_id']+' locked sensitivity configuration equals saved configuration',r['config'],read(cfgp),udpl,'runs.'+r['run_id']+'.config')
for root,rel,expected in [(M,'FINAL_MAINLINE_RETRAIN_V2_LOCK.sha256',flh),(M,'05_configs/preregistration_lock.sha256',prh),(U,'SENSITIVITY_MODEL_LOCK.sha256',udh)]:
 sp=root/rel;evidence(sp,'lock digest sidecar');check(str(sp.name)+' matches actual lock',sp.read_text(encoding='utf-8-sig').strip().split()[0],expected,sp,'first token')
parse=lambda x:datetime.datetime.fromisoformat(x)
for p in primary:
 check(p['run_id']+' preregistered before training and complete before final lock',parse(pr['created'])<=parse(p['started'])<=parse(p['completed'])<=parse(fl['created']),True,flp,'created and primary run start/completion')
check('final mainline lock precedes first supplementary prediction log',parse(fl['created'])<parse(slog('predictions_complete')[1]['time']),True,logp,'first predictions_complete.time')
u_lock=next(r for r in ul if r['event']=='model_lock_complete');u_supp=next(r for r in ul if r['phase']=='supplementary')
check('U12 model lock precedes supplementary-phase guard',parse(u_lock['time'])<parse(u_supp['time']),True,ua,'model_lock_complete.time and first supplementary phase.time')

issues=[c for c in checks if not c['pass']]
meta={'audit_date':'2026-10-26','timezone':'Asia/Shanghai; content timestamps with +0800 are UTC+08:00','scope':'Read-only artifact/hash/chronology verification; no experiment reruns; no DOCX edits; unrelated exploration excluded.','path_migration':'Historical ${SOURCE_ROOT} references are resolved to ${SOURCE_ROOT} without modifying source files.','limitations':['Original initial split-decision clock time is not separately recorded; final split manifests were hash-bound by the dated preregistration.','Exact selected-checkpoint save clock is not separately retained; a run completion record and hash demonstrate existence by that time.','The first human reading of supplementary results is not logged; computation/progress timestamps must not be described as first human access.','Capacity protocol contains date 2026-10-07 but no training/evaluation wall-clock timestamp; order is supported by hashes and evaluator source sequence.','Filesystem mtimes are metadata only and not used as chronology evidence.','No comprehensive edit-history or human-access log exists in the scoped artifacts; later baseline identity is checked through byte-level hashes.'],'primary_checkpoints':primary,'hash_checks_total':len(checks),'hash_checks_failed':len(issues)}
(W/'chronology_ledger.json').write_text(json.dumps({'metadata':meta,'events':rows,'checks':checks},ensure_ascii=False,indent=2),encoding='utf-8')
with (W/'chronology_ledger.csv').open('w',newline='',encoding='utf-8-sig') as f:
 cw=csv.DictWriter(f,fieldnames=list(rows[0]));cw.writeheader();cw.writerows(rows)
(W/'chronology_evidence_manifest.json').write_text(json.dumps({'metadata':meta,'artifacts':list(manifest.values()),'checks':checks},ensure_ascii=False,indent=2),encoding='utf-8')
short=lambda h:h[:10]
lines=['# Chronology audit','',f'{len(checks)} checks; {len(issues)} failed. Sources were read only. No training or inference was run.','',
'## Suggested compact appendix table','',
'All clock times below are UTC+08:00. “By” indicates an upper bound, not the unrecorded original decision/write instant.','',
'| Date / time (2026) | Recorded event | Retained evidence (SHA-256 prefix) | Effect on primary model |',
'|---|---|---|---|',
f'| By Sep 11, 23:50:55 | Final split manifests and fixed architecture/hyperparameters bound to preregistration | Preregistration `{short(prh)}`; fixed plan `{short(evidence(M/"05_configs/fixed_finalfit_plan.json"))}` | Primary specification fixed |',
f'| Sep 12, 00:15:35–00:27:46 | Five primary runs; validation-selected checkpoints existed by run completion | Run manifests; checkpoint hashes S1–S5 listed below | Five primary checkpoints established |',
f'| Sep 12, 02:40:50 | Mainline checkpoint/configuration lock | Final mainline lock `{short(flh)}` | Primary frozen |',
f'| Sep 16, 11:49:13 | Supplementary cohort frozen: 3,503 admissions | Progress log; data lock `{short(sdh)}` | No change |',
f'| Sep 16, 15:18:14–15:28:22 | Supplementary predictions and statistics generated; primary predictions first logged at 15:18:43 | Progress log `{short(evidence(logp))}`; model lock `{short(smh)}` | No change |',
f'| Oct 7 (protocol date only) | Fixed lightweight diagnostic; five selected checkpoints locked before same-cohort evaluation | Capacity protocol `{short(cph)}`; evaluation lock `{short(ceh)}` | No replacement; original primary results reused |',
f'| Oct 8, 19:48:43–20:25:49 | Sampling/teacher sensitivity plan checked; 15 diagnostic checkpoints trained and locked | Sensitivity plan `{short(planh)}`; model lock `{short(udh)}` | No replacement |',
f'| Oct 8, 20:26:01–20:27:24 | Locked sensitivity models evaluated on the same supplementary cohort | Access audit `{short(evidence(ua))}`; inference completion `{short(evidence(ui))}` | No replacement |','',
'Table note: The supplementary timestamps record machine prediction/statistics events, not the first human reading, for which no access log was retained. The lightweight protocol has date-only precision; the retained checkpoint hashes and evaluator source establish selection/locking before evaluation, but no exact completion clock is recorded. Later diagnostic results are post-validation analyses of the same cohort. Full paths, full hashes, event fields and qualifications are in the electronic ledger.','',
'## Primary checkpoints','',
'| Seed | Start | Completion (checkpoint exists by this time) | Selected epoch | SHA-256 |','|---|---|---|---|---|']
for p in primary:lines.append(f'| {p["seed"]} | {p["started"]} | {p["completed"]} | {p["best_epoch"]} | `{p["checkpoint_sha256"]}` |')
lines+=['','All five current checkpoint byte hashes match their own run manifests, the 12 September final mainline lock, the supplementary model lock, and the later U12 baseline bindings. The final mainline lock hash also matches both supplementary and U12 references. All 15 U12 and five lightweight checkpoint hashes match their own evaluation locks.',f'The 35 current-model capacity result rows (seven combinations × five seeds) reproduce the original supplementary AUPRC/AUROC/Brier values; maximum absolute difference: {maxdiff:.3g}. The capacity source-stat snapshot contains sizes/mtimes, not cryptographic checkpoint hashes; it is not treated as a cryptographic identity proof.','',
'## Necessary qualifications','']+[f'- {x}' for x in meta['limitations']]
lines+=['','## Suggested manuscript wording','','The primary configurations and split manifests were bound to the preregistration on 11 September 2026, and the selected checkpoints were included in the final mainline lock on 12 September, before supplementary predictions and statistics were generated on 16 September. Subsequent capacity and sampling/teacher analyses used the same supplementary cohort as diagnostics and did not replace the registered primary checkpoints. These dates refer to retained computation records; the first human reading of the supplementary results was not separately logged.','',
'## Failed checks','',json.dumps(issues,ensure_ascii=False,indent=2) if issues else 'None.','']
(W/'chronology_report.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({'events':len(rows),'artifacts':len(manifest),'checks':len(checks),'failed':len(issues),'issues':issues,'report':str(W/'chronology_report.md')},ensure_ascii=False))
