"""Lock S05 pressure plan using byte hashes/manifest metadata only; no outcome or prediction values."""
from pathlib import Path
import json,hashlib,shutil,ast
D=Path(__file__).resolve().parents[1];TOP=D.parents[1]
P=Path(r'C:\Users\bjyid\Desktop\Topic1投稿\Topic1_独立验证整理\Topic1_P1-13_掩码随机性敏感性实验')
S=Path(r'E:\new topic1\supplementary_validation_cxr_early_v1')
R=Path(r'C:\Users\bjyid\Documents\New project\Topic1_DrFuse_FlexMoE_原始机制恢复_20261128')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for v in iter(lambda:f.read(1048576),b''):h.update(v)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
(D/'masks').mkdir(exist_ok=True);sources=[];pred=[];masks=[]
def pin(path):
 path=Path(path);sources.append(dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size));return sources[-1]['sha256']
for seed in [20260904]+list(range(1001,1011)):
 path=P/'inputs/original_masks.npz' if seed==20260904 else P/f'masks/mask_seed_{seed}.npz'
 h=pin(path);target=D/f'masks/mask_seed_{seed}.npz'
 if target.exists():assert sha(target)==h
 else:shutil.copyfile(path,target)
 assert sha(target)==h
 masks.append(dict(mask_seed=seed,source=str(path),local=target.relative_to(D).as_posix(),sha256=h))
assert sha(P/'inputs/original_masks.npz')==sha(S/'data/masks.npz')
for model in ['proposed','combination_specific','drfuse_restored','flex_restored']:
 for seed in range(20260904,20260909):
  if model in ['proposed','combination_specific']:
   f=S/f'predictions/{seed}/{model}/logits.npz';meta=S/f'predictions/{seed}/{model}/manifest.json';m=read(meta)
   assert m['status']=='COMPLETE' and m['method']==model and m['seed']==seed
   assert set(m['bindings'])=={'001','010','100','011','101','110','111'}
   assert sha(f)==m['file_sha256'];bindings=m['bindings']
  else:
   f=R/f'evaluation/predictions/{model}/{seed}.parquet';meta=f.with_suffix('.json');m=read(meta)
   assert m['status']=='COMPLETE' and m['model']==model and m['seed']==seed and sha(f)==m['prediction_sha256']
   bindings={code:m['checkpoint_sha256'] for code in ['001','010','100','011','101','110','111']}
  h=pin(f);pin(meta);pred.append(dict(model=model,seed=seed,path=str(f),manifest=str(meta),sha256=h,checkpoint_by_combination=bindings))
for p in [P/'inputs/cohort.parquet',P/'inputs/original_patient_bootstrap.npz',P/'statistics/fixed_mask_reproduction.csv',S/'DATA_LOCK.json',S/'MODEL_LOCK.json',R/'ALL_10_FITS_FROZEN.json',P/'src/analyze_masks.py',P/'src/reuse_core.py',TOP/'code/frozen_statistics.py',Path(r'E:\new topic1\mainline_retrain_v2\src\u14\statistics.py')]:pin(p)
assert sha(P/'inputs/cohort.parquet')==sha(S/'data/cohort.parquet')
assert sha(P/'inputs/original_patient_bootstrap.npz')==sha(S/'results/patient_bootstrap.npz')
for f in (D/'code').glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
plan=dict(status='LOCKED_BEFORE_NEW_PRESSURE_EVALUATION',models=['proposed','combination_specific','drfuse_restored','w1','w2','flex_restored'],model_seeds=list(range(20260904,20260909)),mask_seeds=[20260904]+list(range(1001,1011)),rates=[.1,.3,.5,.7,.9],cohort=str(P/'inputs/cohort.parquet'),patient_bootstrap=str(P/'inputs/original_patient_bootstrap.npz'),original_reference=str(P/'statistics/fixed_mask_reproduction.csv'),masks=masks,predictions=pred,immutable_sources=sources,code_sha256={str(f.relative_to(D)):sha(f) for f in (D/'code').glob('*.py')},statistic_wrapper_sha256=sha(TOP/'code/frozen_statistics.py'),required_gates=['s07/S07_COMPLETE.json','s05/W2_FITS_FROZEN.json','s05/evaluation/INFERENCE_COMPLETE.json'],new_predictions='s05/evaluation/predictions/{w1,w2}/{seed}.parquet with individual .json SHA manifests',planned_metric_tasks=6*11*5*5,planned_case_rows=3503*6*11*5*5,training_runs=0,new_neural_forward_passes=0,new_mask_generation=0,bootstrap_replicates=2000,bootstrap_source='Exact original saved3295patient draw matrix, no newly generated draws',metrics=['AUPRC','AUROC','Brier'],aggregation='One allocated-mask probability per admission; metrics across3503mixedcases for eachmodelseed, then mean5 and sampleSD. Never probability ensemble or combination metric average.',paired_comparison='Comparator minus Our; identical saved allocation,patientdraws,modelseed; percentile95 CI of mean5pairedmetric differences',mask_variability='Ten maskseed means summarized bymean,sampleSD,min,max separately from original20260904 fixedmask conditionalpatientCI; empiricalrange is not95CI.',original_check='Our original25wholecohort scores and15conditionalpatientCIs reproduce original saved Figure4 numbers within1e-12',baseline_versions='Current manuscript restoredDrFuse official ranking normalization/restoredFlex firstfive-epoch curriculum; not historical un-restored versions.',case_composition='All55allocations by sevencombinations report admissions,patients,deaths; oldvs10 descriptive distributions; no causal claim.',all_files_new=True,internal251_access=False,unread_3503_labels_and_prediction_values_during_preparation=True)
dump(D/'PRESSURE_PLAN_LOCK.json',plan)
(D/'PRESSURE_PLAN_LOCK.sha256').write_text(sha(D/'PRESSURE_PLAN_LOCK.json')+'\n',encoding='utf-8')
print(json.dumps({'status':plan['status'],'source_files':len(sources),'mask_files':len(masks),'planned_tasks':plan['planned_metric_tasks'],'sha256':sha(D/'PRESSURE_PLAN_LOCK.json')}))