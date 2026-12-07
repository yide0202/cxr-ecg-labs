"""Version 2: bounded LR-only follow-up to the failed five-seed v1 target."""
import argparse,functools,json,shutil,sys,time,traceback
import numpy as np
import torch
from src.data.features_checks import ROOT,digest
from src.data.complete_feature_cache import make_feature_loader,verify_cache
from src.data.dataloader_factory_temporal import set_loader_epoch
from src.models.complete_transformer_revision import RevisedCompleteTransformer
from src.training.trainer import Trainer,write_json
from src.training.complete_locked import optimizer_for
from src.training.run_complete import reconcile
from src.training.run_transformer_revision import PLAN as V1_PLAN,load_plan as load_v1
from src.evaluation.evaluator import evaluate
from src.utils.seed import seed_everything

PLAN=ROOT/'05_configs/transformer_revision_v2_plan.json'
AUDIT=ROOT/'01_inventory/u10/transformer_revision_v2'
RUNS=ROOT/'06_runs/complete_runs/transformer_revision_v2'
RECIPES={'lr1e5':1e-5,'lr5e6':5e-6}

def load_plan(sha):
    if digest(PLAN)!=sha:raise ValueError('Plan changed')
    p=json.loads(PLAN.read_text());load_v1(p['v1_plan_sha256'])
    for name,h in p['source_hashes'].items():
        if digest(ROOT/name)!=h:raise ValueError('Source changed: '+name)
    return p

def initialize():
    if PLAN.exists() or RUNS.exists():raise FileExistsError('Existing revision')
    old=load_v1(digest(V1_PLAN))
    failure=ROOT/'01_inventory/u10/transformer_revision_v1/five_seed_comparison.json'
    if json.loads(failure.read_text())['status']!='TARGET_NOT_MET':raise ValueError('No failed predecessor')
    sources={**old['source_hashes'],'src/training/run_transformer_lr_revision.py':digest(__file__),
             'src/analysis/compare_transformer_lr_revision.py':digest(ROOT/'src/analysis/compare_transformer_lr_revision.py')}
    p={'status':'LOCKED','created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
       'v1_plan_sha256':digest(V1_PLAN),'predecessor_failure_sha256':digest(failure),
       'source_hashes':sources,'cohort_sha256':old['cohort_sha256'],'env_spec_hash':old['env_spec_hash'],
       'encoder_sources':old['encoder_sources'],'seeds':old['seeds'],
       'common':{**old['common'],'norm_first':True,'transformer_layers':2},'recipes':RECIPES,
       'pilot_seed_labels':['seed01','seed03'],
       'budget':'Two LR-only recipes x fixed pilot seeds 01/03; eligible selected recipe gets remaining 02/04/05. Maximum seven runs; no further search in this version.',
       'rationale':'v1 improves ranking but fails five-seed Brier gate. Investigate excessive update size with a 10x/20x lower fusion LR while keeping architecture, optimizer, scheduler, weight decay, loss, data and checkpoints fixed.',
       'selection_rule':'Among LR recipes with pilot mean Brier <= original staged Transformer and mean AP > original staged Transformer on seeds01/03, choose highest pilot mean validation AP; ties lower Brier then name. None eligible means stop this version.',
       'success_target':'Unchanged: all-five mean validation AP > original staged Transformer and mean Brier <= original staged Transformer. Also compare matched frozen postln1 control and original frozen concat.',
       'source_basis':['Official installed PyTorch Adam and ReduceLROnPlateau, unchanged implementation.',
          'MeTra pinned README 3947e611e86fa7147d0d34d080a3dfc3c6c5bb22 uses 5e-6 for clinical Transformer training. Here LR alone is tested; this is not a reproduction of MeTra AdamW/cosine, patch tokenization or its results. 1e-5 is an explicitly local intermediate value.'],
       'test_access':False,'new_reference_freezing':False,
       'limitations':['Adaptively chosen second experiment after v1 failure; same repeatedly inspected validation split; exploratory, not independent confirmation.','No warmup, loss change, calibration, modality removal or patch-token expansion is introduced.']}
    AUDIT.mkdir(exist_ok=False);RUNS.mkdir(exist_ok=False);write_json(PLAN,p)
    print(json.dumps({'event':'v2_plan_locked','sha256':digest(PLAN)}),flush=True)

def run(recipe,n,sha):
    p=load_plan(sha)
    if recipe not in p['recipes'] or n not in range(1,6):raise ValueError('Unplanned run')
    label=f'seed{n:02d}'
    if label not in p['pilot_seed_labels']:
        lock=json.loads((AUDIT/'candidate_lock.json').read_text())
        if lock['plan_sha256']!=sha or recipe!=lock['recipe']:raise ValueError('Not selected')
    rid=f'complete_transformer_{recipe}_{label}';folder=RUNS/rid
    if folder.exists():raise FileExistsError('Never overwrite')
    c={**p['common'],'family':'complete_transformer','strategy':'frozen','revision':'transformer_revision_v2',
       'learning_rate':p['recipes'][recipe],'seed':p['seeds'][n-1],'seed_label':label,'run_id':rid}
    sources=p['encoder_sources'][label];verify_cache(c,sources)
    folder.mkdir();write_json(folder/'config.json',c)
    for name in ['src/training/run_transformer_lr_revision.py','src/models/complete_transformer_revision.py']:
        target=folder/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    m={'status':'RUNNING','run_id':rid,'recipe':recipe,'seed':c['seed'],'seed_label':label,'plan_sha256':sha,
       'cohort_sha256':p['cohort_sha256'],'source_hashes':p['source_hashes'],'test_evaluations':0,
       'selection_splits':['train','validation'],'encoder_sources':sources,'configuration_sha256':digest(folder/'config.json'),
       'start_time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'command':[sys.executable,*sys.argv]}
    write_json(folder/'run_manifest.json',m);started=time.perf_counter()
    try:
        torch.set_num_threads(4);seed_everything(c['seed']);model=RevisedCompleteTransformer(c,sources).cuda()
        loaders={s:make_feature_loader(c,sources,s) for s in ['train','validation']}
        seed_everything(c['seed']);opt,sched=optimizer_for(model,c)
        if opt.param_groups[0]['lr']!=c['learning_rate']:raise ValueError('LR wiring')
        ids=[id(x) for g in opt.param_groups for x in g['params']]
        if len(ids)!=len(set(ids)) or set(ids)!={id(x) for x in model.parameters()}:raise ValueError('Optimizer grouping')
        trainer=Trainer(model,opt,c,folder,scheduler=sched)
        ev=functools.partial(evaluate,model_id=rid,seed=c['seed'],threshold=.5)
        trainer.log('revision_start',configuration=c);torch.cuda.reset_peak_memory_stats()
        hist=trainer.fit(loaders['train'],loaders['validation'],ev,prepare_epoch=lambda m,e:m.prepare_epoch(e),set_epoch=set_loader_epoch)
        vm,vp=ev(model,loaders['validation'],'cuda',False);tm,tp=ev(model,loaders['train'],'cuda',False)
        if abs(vm['AUPRC']-trainer.best)>1e-12:raise ValueError('Best replay')
        for s,pred in [('train',tp),('validation',vp)]:reconcile(pred,loaders[s].dataset.cohort,s)
        w=model.attention_audit({k:v.cuda() if torch.is_tensor(v) else v for k,v in next(iter(loaders['validation'])).items()})
        np.save(folder/'attention_audit.npy',w.cpu().numpy(),allow_pickle=False)
        vp.to_parquet(folder/'predictions.parquet',index=False);tp.to_parquet(folder/'train_predictions.parquet',index=False)
        checks={'full_coverage':all(h['train_samples']==5416 for h in hist),'finite':all(np.isfinite([h['train_loss'],h['validation']['loss'],h['max_preclip_grad_norm']]).all() for h in hist),
           'zero_amp_skips':sum(h['amp_skips'] for h in hist)==0,'AP_above_prevalence':vm['AUPRC']>vm['prevalence'],
           'optimizer_groups_exact':True,'validation_replay':True,'alignment':True}
        write_json(folder/'metrics.json',{'validation':vm,'train_at_best':tm,'best_epoch':trainer.best_epoch,'test_evaluated':False})
        load_plan(sha)
        m.update(status='COMPLETE' if all(checks.values()) else 'FAILED_ACCEPTANCE',epochs=len(hist),best_epoch=trainer.best_epoch,
           validation=vm,train_at_best=tm,checks=checks,elapsed_seconds=time.perf_counter()-started,
           head_parameters=sum(x.numel() for name,x in model.named_parameters() if not name.startswith('encoders.')),
           peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
           artifacts={name:digest(folder/name) for name in ['best.ckpt','last.ckpt','history.json','metrics.json','predictions.parquet','train_predictions.parquet','attention_audit.npy']})
        write_json(folder/'run_manifest.json',m);trainer.log('revision_finished',status=m['status'],validation=vm)
        if m['status']!='COMPLETE':raise RuntimeError('Acceptance failure')
    except BaseException as e:
        if m['status']=='RUNNING':m['status']='ERROR'
        m.update(error=repr(e),traceback=traceback.format_exc());write_json(folder/'run_manifest.json',m);raise

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['initialize','run']);a.add_argument('--recipe');a.add_argument('--seed',type=int);a.add_argument('--plan-sha')
    args=a.parse_args();initialize() if args.action=='initialize' else run(args.recipe,args.seed,args.plan_sha)
