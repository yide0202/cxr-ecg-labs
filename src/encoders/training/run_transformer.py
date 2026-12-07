"""Bounded, versioned train/validation-only Transformer revision experiments."""
import argparse, functools, json, shutil, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
from src.data.features_checks import ROOT,digest
from src.data.complete_feature_cache import make_feature_loader,verify_cache,cache_path
from src.data.dataloader_factory_temporal import set_loader_epoch
from src.models.complete_transformer_revision import RevisedCompleteTransformer
from src.training.trainer import Trainer,write_json
from src.training.complete_locked import optimizer_for
from src.training.run_complete import reconcile
from src.evaluation.evaluator import evaluate
from src.utils.seed import seed_everything

AUDIT=ROOT/'01_inventory/u10/transformer_revision_v1'
PLAN=ROOT/'05_configs/transformer_revision_v1_plan.json'
RUNS=ROOT/'06_runs/complete_runs/transformer_revision_v1'
REVISED_SOURCES=['src/models/complete_transformer_revision.py','src/training/run_transformer_revision.py',
                 'tests/test_complete_transformer_revision.py']
RECIPES={
    'postln1':{'norm_first':False,'transformer_layers':1},
    'preln1':{'norm_first':True,'transformer_layers':1},
    'postln2':{'norm_first':False,'transformer_layers':2},
    'preln2':{'norm_first':True,'transformer_layers':2},
}

def load_plan(expected):
    if digest(PLAN)!=expected: raise ValueError('Revision plan changed')
    p=json.loads(PLAN.read_text())
    if digest(ROOT/'05_configs/complete_seed_plan.json')!=p['original_plan_sha256']:
        raise ValueError('Original frozen plan changed')
    for name,sha in p['source_hashes'].items():
        if digest(ROOT/name)!=sha:raise ValueError('Source changed: '+name)
    if digest(ROOT/'05_configs/full_reference_manifest.json')!=p['original_reference_sha256']:
        raise ValueError('Do not overwrite frozen reference')
    return p

def initialize():
    if PLAN.exists() or RUNS.exists():raise FileExistsError('Existing revision')
    old=json.loads((ROOT/'05_configs/complete_seed_plan.json').read_text())
    spec=json.loads((ROOT/'05_configs/env-spec.json').read_text())
    import hashlib
    envhash=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:8]
    if envhash!='978921a8':raise ValueError('Environment spec changed')
    sources={**old['source_hashes'],**{p:digest(ROOT/p) for p in REVISED_SOURCES}}
    p={'status':'LOCKED','created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
       'original_plan_sha256':digest(ROOT/'05_configs/complete_seed_plan.json'),
       'original_reference_sha256':digest(ROOT/'05_configs/full_reference_manifest.json'),
       'cohort_sha256':old['cohort_sha256'],'env_spec_hash':envhash,
       'source_hashes':sources,'encoder_sources':old['encoder_sources'],'common':old['common'],
       'seeds':old['seeds'],'recipes':RECIPES,'pilot_seed_labels':['seed01','seed03'],
       'pilot_budget':'4 mechanism configurations x 2 fixed seeds = 8 runs',
       'confirmation_budget':'Chosen candidate plus postln1 control: remaining seed02, seed04, seed05 (maximum 6 new runs). No unbounded sweep.',
       'same_inputs':'All candidates use the exact same frozen unimodal checkpoints and feature caches per seed. No preprocessing or cohort change.',
       'selection_rule':'Pilot validation mean AUPRC highest among non-control candidates whose mean Brier does not exceed the original staged Transformer on the same two seeds. Ties lower Brier then recipe name. If none qualify, retain failed evidence; do not silently relax rule.',
       'success_target':'On all five seeds, validation mean AUPRC improves over original staged Transformer and mean Brier is no worse; also compare paired postln1 frozen controls. No guarantee of outperforming concatenation.',
       'test_access':False,'test_tuning':False,'new_reference_freezing':False,
       'unmodified_controls':['three modality tokens plus CLS','d128','per-modality biased linear projections','all raw encoder outputs','batch16','BCE weight1','Adam lr1e-4','plateau on BCE','50 epochs maximum','15 early-stopping patience','AP-best checkpoint','FP32','dropout0.1'],
       'changed_factors_only':['post-LN versus pre-LN','one versus two independently initialized official PyTorch TransformerEncoderLayer blocks'],
       'sources':['https://github.com/pytorch/pytorch/blob/v2.12.1/torch/nn/modules/transformer.py',
          'https://github.com/FirasGit/MeTra/blob/3947e611e86fa7147d0d34d080a3dfc3c6c5bb22/classification/models/multi_modal_pretrained_vit_lab.py'],
       'source_scope':'Direct installed official PyTorch implementation. MeTra provides clinical PreNorm/CLS precedent; its patch tokenizer, architecture and results are not reproduced.',
       'findings_to_test':['Original transformer_layers option is hardcoded to one in implementation (not a historical config mismatch because original value was one).',
         'One-layer final CLS cannot consume the non-CLS row updates from that layer. Two layers introduce that route.',
         'Projection bias already represents an additive source embedding; absence of an extra redundant vector alone does not prove loss of identity.',
         'Post-LN versus Pre-LN is an untested quality hypothesis, not yet a confirmed cause.'],
       'limitations':['Single previously inspected validation split; pilot-selected improvements require five-seed confirmation and are exploratory.',
          'Previously inspected test is not an untouched confirmatory holdout. No new test evaluation in this revision.']}
    for label in ['seed01','seed02','seed03','seed04','seed05']:
        cfg={**old['common'],'strategy':'frozen','seed_label':label,'seed':old['seeds'][int(label[-2:])-1]}
        verify_cache(cfg,old['encoder_sources'][label])
    RUNS.mkdir();write_json(PLAN,p)
    print(json.dumps({'event':'revision_plan_locked','sha256':digest(PLAN),'env_hash':envhash}),flush=True)

def run(recipe,seed_number,sha):
    p=load_plan(sha)
    if recipe not in p['recipes'] or seed_number not in range(1,6):raise ValueError('Unplanned run')
    label=f'seed{seed_number:02d}'
    if label not in p['pilot_seed_labels']:
        lock=json.loads((AUDIT/'candidate_lock.json').read_text())
        if lock['plan_sha256']!=sha or recipe not in ['postln1',lock['recipe']]:raise ValueError('Not a confirmation candidate')
    run_id=f'complete_transformer_{recipe}_{label}'
    folder=RUNS/run_id
    if folder.exists():raise FileExistsError('Never overwrite a run')
    config={**p['common'],**p['recipes'][recipe],'family':'complete_transformer','strategy':'frozen',
      'seed':p['seeds'][seed_number-1],'seed_label':label,'run_id':run_id,'revision':'transformer_revision_v1'}
    sources=p['encoder_sources'][label];verify_cache(config,sources)
    folder.mkdir();write_json(folder/'config.json',config)
    for name in REVISED_SOURCES:
        target=folder/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    manifest={'status':'RUNNING','run_id':run_id,'recipe':recipe,'seed':config['seed'],'seed_label':label,
      'plan_sha256':sha,'source_hashes':p['source_hashes'],'cohort_sha256':p['cohort_sha256'],
      'test_evaluations':0,'selection_splits':['train','validation'],'encoder_sources':sources,
      'configuration_sha256':digest(folder/'config.json'),'start_time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
      'command':[sys.executable,*sys.argv]}
    write_json(folder/'run_manifest.json',manifest)
    start=time.perf_counter()
    try:
        torch.set_num_threads(4);seed_everything(config['seed'])
        model=RevisedCompleteTransformer(config,sources).cuda()
        loaders={s:make_feature_loader(config,sources,s) for s in ['train','validation']}
        seed_everything(config['seed'])
        opt,sched=optimizer_for(model,config)
        trainer=Trainer(model,opt,config,folder,scheduler=sched)
        ev=functools.partial(evaluate,model_id=run_id,seed=config['seed'],threshold=.5)
        trainer.log('revision_start',configuration=config,train_rows=len(loaders['train'].dataset),
                    validation_rows=len(loaders['validation'].dataset))
        torch.cuda.reset_peak_memory_stats()
        hist=trainer.fit(loaders['train'],loaders['validation'],ev,
                        prepare_epoch=lambda m,e:m.prepare_epoch(e),set_epoch=set_loader_epoch)
        vm,vp=ev(model,loaders['validation'],'cuda',False)
        tm,tp=ev(model,loaders['train'],'cuda',False)
        if abs(vm['AUPRC']-trainer.best)>1e-12:raise ValueError('Best checkpoint replay mismatch')
        for s,pred in [('train',tp),('validation',vp)]:reconcile(pred,loaders[s].dataset.cohort,s)
        weights=model.attention_audit({k:v.cuda() if torch.is_tensor(v) else v for k,v in next(iter(loaders['validation'])).items()})
        np.save(folder/'attention_audit.npy',weights.cpu().numpy(),allow_pickle=False)
        vp.to_parquet(folder/'predictions.parquet',index=False);tp.to_parquet(folder/'train_predictions.parquet',index=False)
        checks={'all_epochs_full_coverage':all(r['train_samples']==5416 for r in hist),
                'finite_gradients_losses':all(np.isfinite([r['train_loss'],r['validation']['loss'],r['max_preclip_grad_norm']]).all() for r in hist),
                'zero_amp_skips':sum(r['amp_skips'] for r in hist)==0,
                'AP_above_prevalence':vm['AUPRC']>vm['prevalence'],'validation_replay':True,'alignment':True}
        metrics={'validation':vm,'train_at_best':tm,'best_epoch':trainer.best_epoch,'test_evaluated':False}
        write_json(folder/'metrics.json',metrics)
        load_plan(sha)
        manifest.update(status='COMPLETE' if all(checks.values()) else 'FAILED_ACCEPTANCE',
          epochs=len(hist),best_epoch=trainer.best_epoch,validation=vm,train_at_best=tm,checks=checks,
          elapsed_seconds=time.perf_counter()-start,head_parameters=sum(p.numel() for n,p in model.named_parameters() if not n.startswith('encoders.')),
          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
          artifacts={n:digest(folder/n) for n in ['best.ckpt','last.ckpt','history.json','metrics.json','predictions.parquet','train_predictions.parquet','attention_audit.npy']})
        write_json(folder/'run_manifest.json',manifest)
        trainer.log('revision_finished',status=manifest['status'],validation=vm)
        if manifest['status']!='COMPLETE':raise RuntimeError('Revision acceptance failure')
    except BaseException as e:
        if manifest['status']=='RUNNING':manifest['status']='ERROR'
        manifest.update(error=repr(e),traceback=traceback.format_exc())
        write_json(folder/'run_manifest.json',manifest);raise

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['initialize','run'])
    a.add_argument('--recipe');a.add_argument('--seed',type=int);a.add_argument('--plan-sha')
    args=a.parse_args()
    if args.action=='initialize':initialize()
    else:run(args.recipe,args.seed,args.plan_sha)

