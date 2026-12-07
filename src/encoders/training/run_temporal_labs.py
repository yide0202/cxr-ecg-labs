"""User-authorized single-seed Labs-only retraining after G3 data repair."""
from pathlib import Path
import argparse,functools,hashlib,importlib.metadata,json,platform,shutil,sys,time,traceback
import numpy as np
import pandas as pd
import torch,yaml
from src.data.features_checks import ROOT,digest,verify_lineage
from src.data.labs_revision import active_labs
from src.data.dataloader_factory import make_dataloader,set_loader_epoch
from src.data.tri_modal_dataset import sample_hash
from src.models.labs_baseline import LabsBaseline,OfficialFocalLoss
from src.training.trainer import Trainer,write_json
from src.training.unimodal_locked import build_optimizer
from src.evaluation.evaluator import evaluate,binary_metrics
from src.utils.seed import seed_everything

RUN_ID='labs_seed01_g3_focal'
PLAN=ROOT/'05_configs/labs_seed01_g3_focal_plan.json'
CFG=ROOT/f'05_configs/{RUN_ID}.yaml'
SOURCE=['src/training/run_g3_labs.py','src/training/trainer.py','src/training/unimodal_locked.py',
    'src/evaluation/evaluator.py','src/data/repair_g3_labs.py','src/data/labs_preprocessing.py',
    'src/data/labs_revision.py','src/data/u08_audit.py','src/data/tri_modal_dataset.py',
    'src/data/dataloader_factory.py','src/data/collate.py','src/utils/seed.py',
    'src/models/labs_baseline.py','src/models/rtdl_official.py','tests/test_g3_repair.py']

def once(path,content):
    if path.exists():raise FileExistsError('Preserve existing artifact: '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(content,encoding='utf-8')

def initialize():
    c,h=verify_lineage(ROOT);folder,revision=active_labs(ROOT)
    assert len(c)==6085 and revision['revision']=='v2_storetime'
    base_path=ROOT/'05_configs/labs_seed01_focal.yaml'
    base=yaml.safe_load(base_path.read_text())
    train=c[c.split.eq('train')];positive=int(train.hospital_expire_flag.sum())
    assert len(train)==5416 and positive==514
    cfg={**base,'run_id':RUN_ID,'cohort_sha256':h,'data_revision':'v2_storetime',
        'labs_tensor_sha256':digest(folder/'labs_features_v1.parquet'),'labs_stats_sha256':digest(folder/'stats.json'),
        'focal_alpha':float(1-positive/len(train)),'train_rows':len(train),'train_positive':positive,
        'scope':'Single original seed20260904; Labs only; no test evaluation; not five-seed replacement.',
        'base_config':'05_configs/labs_seed01_focal.yaml','data_revision_sha256':digest(ROOT/'05_configs/labs_data_revision.json'),
        'recipe_basis':{'model':'Direct SHA-pinned official RTDL MLP, 100 inputs, two width128 hidden blocks and output, dropout0.1.',
            'training':'Official torchvision sigmoid_focal_loss alpha=train negative fraction, gamma2; AdamW lr.001 wd.01; original 50 epochs/patience15 and validation AP best checkpoint.',
            'changes':'G3 filtered Labs, three approved train exclusions, new train-only preprocessing; alpha recomputed by unchanged train-label rule. No hyperparameter search or probability calibration.'}}
    assert cfg['loss']=='official_sigmoid_focal' and not cfg['test_access']
    spec=json.loads((ROOT/'05_configs/env-spec.json').read_text())
    spec_hash=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:8]
    assert spec_hash=='978921a8'
    ref=json.loads((ROOT/'06_runs/labs_seed05/environment.txt').read_text())
    assert sys.version==ref['python'] and torch.__version__==ref['torch']
    for package,version in ref['packages'].items():assert importlib.metadata.version(package)==version
    once(CFG,yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
    data=[ROOT/'05_configs/labs_data_revision.json',ROOT/revision['cohort_path'],ROOT/revision['time_index_path'],
        folder/'data_revision.json',folder/'u07_manifest.json',folder/'audit/g3_repair_acceptance.json',
        folder/'labs_features_v1.parquet',folder/'stats.json',folder/'labs_scaler.pkl',folder/'labs_clipping.json',
        folder/'audit/g3_dataset_tests.xml',base_path,ROOT/'requirements.lock']
    protected=[ROOT/'02_cohort/cohort_index_v1.parquet',ROOT/'03_processed/labs/v1/labs_features_v1.parquet',
        ROOT/'06_runs/run_index.csv',ROOT/'09_tables/unimodal_baseline_report.xlsx']
    for run in (ROOT/'06_runs').iterdir():
        if run.is_dir() and run.name.startswith(('labs_seed','cxr_seed','ecg_seed')):
            protected.extend(p for p in run.iterdir() if p.name in ['metrics.json','history.json','predictions.parquet','test_predictions.parquet','run_manifest.json'])
    def mapping(paths):return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in paths}
    plan={'run_id':RUN_ID,'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'configuration_sha256':digest(CFG),
        'cohort_sha256':h,'source_hashes':mapping([ROOT/p for p in SOURCE]),'data_hashes':mapping(data),
        'preservation_hashes':mapping(protected),'environment_spec_hash':spec_hash,'environment_rebuilt':False,
        'environment_note':'Warm reuse; core versions match prior completed Labs run. Early ledger package-lock hash is stale; actual lock hash recorded in data_hashes. No installs.',
        'train_rows':len(train),'train_positive':positive,'alpha_old':base['focal_alpha'],'alpha_new':cfg['focal_alpha'],
        'test_evaluations':0,'selection_splits':['train','validation'],'independent_seeds':1,
        'caveats':['Original seed reused; no new multi-seed stability claim.','Earlier historical test results already exposed; this run does not read test for training or evaluation.',
            'Old models used old training cohort; no claim of a newly matched three-modality comparison.','Raw focal probabilities may remain poorly calibrated.']}
    once(PLAN,json.dumps(plan,indent=2,ensure_ascii=False,allow_nan=False))
    print(json.dumps({'status':'PLAN_LOCKED','run_id':RUN_ID,'plan_sha256':digest(PLAN),'alpha':cfg['focal_alpha']}),flush=True)

def verify_plan(expected):
    if digest(PLAN)!=expected:raise ValueError('Plan changed')
    plan=json.loads(PLAN.read_text())
    if digest(CFG)!=plan['configuration_sha256']:raise ValueError('Config changed')
    for section in ['source_hashes','data_hashes','preservation_hashes']:
        for path,sha in plan[section].items():
            if digest(ROOT/path)!=sha:raise ValueError('Artifact changed: '+path)
    return plan

def train(expected):
    plan=verify_plan(expected);cfg=yaml.safe_load(CFG.read_text());run=ROOT/'06_runs'/RUN_ID
    if run.exists():raise FileExistsError('No implicit resume or overwrite')
    run.mkdir();shutil.copy2(CFG,run/'config.yaml')
    for path in SOURCE:
        dst=run/'code_snapshot'/path;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,dst)
    torch.set_num_threads(4);seed_everything(cfg['seed'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    runtime={'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
        'platform':platform.platform(),'environment_spec_hash':plan['environment_spec_hash'],'rebuilt':False,
        'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','torchvision']}}
    write_json(run/'environment.txt',runtime)
    manifest={'run_id':RUN_ID,'status':'RUNNING','seed':cfg['seed'],'cohort_sha256':cfg['cohort_sha256'],
        'plan_sha256':expected,'configuration_sha256':digest(CFG),'source_hashes':plan['source_hashes'],
        'command':[sys.executable,*sys.argv],'started_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'test_evaluations':0,'selection_splits':['train','validation'],'data_revision':'v2_storetime'}
    write_json(run/'run_manifest.json',manifest);start=time.perf_counter()
    try:
        loaders={s:make_dataloader(s,batch_size=cfg['batch_size'],num_workers=cfg['num_workers'],
            modalities=['labs'],seed=cfg['seed'],augment=False,drop_last=False) for s in ['train','validation']}
        for s,loader in loaders.items():
            assert loader.dataset.cohort_sha256==cfg['cohort_sha256'] and loader.dataset.labs_revision['revision']=='v2_storetime'
            assert digest(loader.dataset.labs_dir/'labs_features_v1.parquet')==cfg['labs_tensor_sha256']
        tc=loaders['train'].dataset.cohort
        assert len(tc)==cfg['train_rows'] and int(tc.hospital_expire_flag.sum())==cfg['train_positive']
        model=LabsBaseline(cfg).cuda();optimizer,scheduler=build_optimizer(model,'labs',cfg)
        trainer=Trainer(model,optimizer,cfg,run,scheduler=scheduler);trainer.criterion=OfficialFocalLoss(cfg)
        evaluator=functools.partial(evaluate,model_id=RUN_ID,seed=cfg['seed'],threshold=.5)
        trainer.log('start',configuration=cfg,train_rows=len(tc),validation_rows=len(loaders['validation'].dataset))
        torch.cuda.reset_peak_memory_stats()
        history=trainer.fit(loaders['train'],loaders['validation'],evaluator,set_epoch=set_loader_epoch)
        metrics,predictions=evaluator(model,loaders['validation'],trainer.device,trainer.amp)
        assert abs(metrics['AUPRC']-trainer.best)<1e-12
        val=loaders['validation'].dataset.cohort
        gt={sample_hash(s):int(y) for s,y in zip(val.sample_id,val.hospital_expire_flag)}
        assert predictions.sample_id_hash.is_unique and set(predictions.sample_id_hash)==set(gt)
        assert all(gt[s]==int(y) for s,y in zip(predictions.sample_id_hash,predictions.label))
        assert set(predictions.modality_mask)=={'001'} and set(predictions.split)=={'validation'}
        recalculated=binary_metrics(predictions.label.to_numpy(),predictions.probability.to_numpy())
        for k in ['AUROC','AUPRC','F1','Sensitivity','Specificity','Brier']:assert abs(metrics[k]-recalculated[k])<1e-12
        predictions.to_parquet(run/'predictions.parquet',index=False)
        write_json(run/'metrics.json',{'validation':metrics,'validation_mean_probability':float(predictions.probability.mean()),
            'best_epoch':trainer.best_epoch,'test_evaluated':False})
        checks={'finite':all(np.isfinite([r['train_loss'],r['max_preclip_grad_norm'],r['validation']['loss']]).all() for r in history),
            'all_train_samples_each_epoch':all(r['train_samples']==len(tc) for r in history),
            'no_amp_skips':sum(r['amp_skips'] for r in history)==0,
            'auprc_above_prevalence':metrics['AUPRC']>metrics['prevalence'],
            'loss_decreased':np.mean([r['train_loss'] for r in history[-3:]])<np.mean([r['train_loss'] for r in history[:3]]),
            'best_checkpoint_replay':True,'prediction_label_alignment':True}
        checks={k:bool(v) for k,v in checks.items()}
        verify_plan(expected)
        manifest.update(status='COMPLETE' if all(checks.values()) else 'FAILED_ACCEPTANCE',epochs=len(history),
            best_epoch=trainer.best_epoch,validation=metrics,validation_mean_probability=float(predictions.probability.mean()),
            elapsed_seconds=time.perf_counter()-start,acceptance=checks,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            artifacts={n:digest(run/n) for n in ['best.ckpt','last.ckpt','history.json','metrics.json','predictions.parquet']})
        write_json(run/'run_manifest.json',manifest)
        trainer.log('run_finished',status=manifest['status'],validation=metrics,mean_probability=manifest['validation_mean_probability'])
        if manifest['status']!='COMPLETE':raise RuntimeError('Training acceptance failed')
    except Exception as exc:
        manifest.update(status='ERROR' if manifest['status']=='RUNNING' else manifest['status'],error=repr(exc),traceback=traceback.format_exc())
        write_json(run/'run_manifest.json',manifest);raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--initialize',action='store_true');parser.add_argument('--plan-sha')
    args=parser.parse_args()
    if args.initialize:initialize()
    elif args.plan_sha:train(args.plan_sha)
    else:parser.error('Use --initialize or --plan-sha')
