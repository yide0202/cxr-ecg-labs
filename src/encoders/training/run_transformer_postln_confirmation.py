"""Version 3: explicitly adaptive confirmation of the archived post-LN/depth-2 pilot."""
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

PLAN=ROOT/'05_configs/transformer_revision_v3_plan.json'
AUDIT=ROOT/'01_inventory/u10/transformer_revision_v3'
RUNS=ROOT/'06_runs/complete_runs/transformer_revision_v3'

def load_plan(sha):
    if digest(PLAN)!=sha:raise ValueError('Plan changed')
    p=json.loads(PLAN.read_text());load_v1(p['v1_plan_sha256'])
    for name,h in p['source_hashes'].items():
        if digest(ROOT/name)!=h:raise ValueError('Source changed: '+name)
    for name,h in p['antecedent_hashes'].items():
        if digest(ROOT/name)!=h:raise ValueError('Antecedent changed: '+name)
    return p

def initialize():
    if PLAN.exists() or RUNS.exists():raise FileExistsError('Existing version')
    old=load_v1(digest(V1_PLAN))
    paths=['01_inventory/u10/transformer_revision_v1/five_seed_comparison.json',
           '01_inventory/u10/transformer_revision_v1/pilot_comparison.json',
           '01_inventory/u10/transformer_revision_v2/pilot_comparison.json']
    if json.loads((ROOT/paths[0]).read_text())['status']!='TARGET_NOT_MET':raise ValueError('v1 not negative')
    if json.loads((ROOT/paths[2]).read_text())['status']!='NO_QUALIFYING_CANDIDATE':raise ValueError('v2 not negative')
    sources={**old['source_hashes'],'src/training/run_transformer_postln_confirmation.py':digest(__file__),
             'src/analysis/compare_transformer_postln_confirmation.py':digest(ROOT/'src/analysis/compare_transformer_postln_confirmation.py')}
    pilot=json.loads((ROOT/paths[1]).read_text())
    archived=[r for r in pilot['rows'] if r['recipe']=='postln2']
    if {r['seed_label'] for r in archived}!={'seed01','seed03'}:raise ValueError('Missing archived pilot')
    preserved={}
    for r in archived:
        path=ROOT/'06_runs/complete_runs/transformer_revision_v1'/r['run_id']/'run_manifest.json'
        if digest(path)!=r['run_manifest_sha256']:raise ValueError('Archived pilot changed')
        preserved[str(path.relative_to(ROOT)).replace('\\','/')]=digest(path)
    p={'status':'LOCKED','created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'v1_plan_sha256':digest(V1_PLAN),
       'source_hashes':sources,'antecedent_hashes':{**{name:digest(ROOT/name) for name in paths},**preserved},
       'cohort_sha256':old['cohort_sha256'],'env_spec_hash':old['env_spec_hash'],
       'encoder_sources':old['encoder_sources'],'seeds':old['seeds'],
       'common':{**old['common'],'norm_first':False,'transformer_layers':2},'recipes':{'postln2':1e-4},
       'candidate':'postln2','archived_pilot_rows':archived,'new_seed_numbers':[2,4,5],
       'budget':'Exactly three additional seeds for an already-run architecture; no new LR, loss, pooling or optimizer search.',
       'rationale':'The original post-LN/depth-2 pilot had AP close to selected pre-LN/depth-2 and lower Brier. It was not the v1 AP winner. After v1 and v2 fail, openly evaluate this pre-existing probability-quality alternative; do not relabel it as the original prespecified winner.',
       'success_target':'Unchanged: all-five mean validation AP > original staged Transformer and mean Brier <= original staged Transformer; report matched postln1 and concat comparisons.',
       'selection':'Fixed postln2 for this adaptive follow-up, no reselection during remaining three runs. Reuse actual seed01/03 pilot checkpoints without retraining or editing.',
       'test_access':False,'new_reference_freezing':False,
       'limitations':['Post-hoc validation-guided alternative after two failed versions. Not independent confirmation and not a guarantee of architecture superiority.',
                      'Do not overwrite v1/v2 targets, candidate locks, old checkpoint epochs or original full reference.']}
    AUDIT.mkdir(exist_ok=False);RUNS.mkdir(exist_ok=False);write_json(PLAN,p)
    write_json(AUDIT/'candidate_lock.json',{'recipe':'postln2','plan_sha256':digest(PLAN),'adaptive':True,'test_access':False})
    print(json.dumps({'event':'v3_plan_locked','sha256':digest(PLAN)}),flush=True)


def run(recipe,n,sha):
    p=load_plan(sha)
    if recipe not in p['recipes'] or n not in range(1,6):raise ValueError('Unplanned run')
    label=f'seed{n:02d}'
    if n not in p['new_seed_numbers']:raise ValueError('Archived seeds must not be retrained')
    rid=f'complete_transformer_{recipe}_{label}';folder=RUNS/rid
    if folder.exists():raise FileExistsError('Never overwrite')
    c={**p['common'],'family':'complete_transformer','strategy':'frozen','revision':'transformer_revision_v3',
       'learning_rate':p['recipes'][recipe],'seed':p['seeds'][n-1],'seed_label':label,'run_id':rid}
    sources=p['encoder_sources'][label];verify_cache(c,sources)
    folder.mkdir();write_json(folder/'config.json',c)
    for name in ['src/training/run_transformer_postln_confirmation.py','src/models/complete_transformer_revision.py']:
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
    a=argparse.ArgumentParser();a.add_argument('action',choices=['initialize','run']);a.add_argument('--recipe',default='postln2');a.add_argument('--seed',type=int);a.add_argument('--plan-sha')
    args=a.parse_args();initialize() if args.action=='initialize' else run(args.recipe,args.seed,args.plan_sha)
