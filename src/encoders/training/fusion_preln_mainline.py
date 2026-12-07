"""User-selected one-layer Pre-LN completion and G6; no hyperparameter search.

Reuses the existing official PyTorch model, Trainer, loaders and evaluator.
Historical plans/runs/reference remain byte-for-byte unchanged.
"""
import argparse, functools, hashlib, json, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from src.data.features_checks import ROOT, digest, verify_lineage
from src.data.tri_modal_dataset import sample_hash
from src.data.complete_feature_cache import make_feature_loader, verify_cache
from src.data.dataloader_factory_temporal import set_loader_epoch
from src.models.complete_transformer_revision import RevisedCompleteTransformer
from src.training.trainer import Trainer, write_json
from src.training.complete_locked import optimizer_for
from src.training.run_complete import raw_loader, reconcile
from src.evaluation.evaluator import evaluate, binary_metrics
from src.utils.seed import seed_everything

VERSION='u10_preln1_v1'
CFG=ROOT/'05_configs'/VERSION
AUD=ROOT/'01_inventory/u10'/VERSION
RUN=ROOT/'06_runs/complete_runs'/VERSION
EVAL=ROOT/'06_runs/complete_evaluation'/VERSION
ANA=ROOT/'07_analysis'/VERSION
PLAN=CFG/'mainline_plan.json'
METRICS=('AUPRC','AUROC','F1','Sensitivity','Specificity','Brier')

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def rel(p): return Path(p).relative_to(ROOT).as_posix()
def once(p,obj):
    p=Path(p)
    if p.exists(): raise FileExistsError(str(p))
    p.parent.mkdir(parents=True,exist_ok=True); write_json(p,obj)
def check_hashes(mapping):
    for name,h in mapping.items():
        if digest(ROOT/name)!=h: raise ValueError('Changed: '+name)
def run_folder(n):
    return (ROOT/'06_runs/complete_runs/transformer_revision_v1' if n in (1,3) else RUN)/f'complete_transformer_preln1_seed{n:02d}'
def verify_run(folder):
    m=read(folder/'run_manifest.json'); c=read(folder/'config.json')
    if m['status']!='COMPLETE' or c['norm_first'] is not True or c['transformer_layers']!=1 or c['strategy']!='frozen':
        raise ValueError('Incomplete/wrong Pre-LN run')
    if digest(folder/'config.json')!=m['configuration_sha256']: raise ValueError('Configuration changed')
    for name,h in m['artifacts'].items():
        if digest(folder/name)!=h: raise ValueError('Run artifact changed: '+name)
    return c,m

def initialize():
    p=read(ROOT/'05_configs/complete_seed_plan.json')
    old=read(ROOT/'05_configs/transformer_revision_v1_plan.json')
    check_hashes(old['source_hashes'])
    c,sha=verify_lineage()
    if sha!=p['cohort_sha256']: raise ValueError('Cohort changed')
    env=read(ROOT/'05_configs/env-spec.json')
    if hashlib.sha256(json.dumps(env,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:8]!='978921a8':
        raise ValueError('Environment changed')
    configs={}
    for n in range(1,6):
        label=f'seed{n:02d}'
        configs[label]={**p['common'],'norm_first':True,'transformer_layers':1,
            'family':'complete_transformer','strategy':'frozen','seed_label':label,'seed':p['seeds'][n-1],
            'run_id':f'complete_transformer_preln1_{label}','revision':VERSION}
        verify_cache(configs[label],p['encoder_sources'][label])
        if n in (1,3):
            cfg,m=verify_run(run_folder(n))
            if {k:v for k,v in cfg.items() if k!='revision'}!={k:v for k,v in configs[label].items() if k!='revision'}:
                raise ValueError('Reused run not identical recipe')
    preserved={**old['source_hashes'],**p['data_hashes']}
    for name in ['05_configs/full_reference_manifest.json','05_configs/complete_evaluation_lock.json',
                 '07_analysis/complete_gain_bootstrap.csv','07_analysis/complete_statistics.json',
                 'src/training/u10_preln_mainline.py']:
        preserved[name]=digest(ROOT/name)
    for n in (1,3):
        for name in ['run_manifest.json','config.json','best.ckpt','metrics.json','predictions.parquet']:
            path=run_folder(n)/name;preserved[rel(path)]=digest(path)
    once(PLAN,{'status':'LOCKED','created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'user_choice':'Use existing 1-layer Pre-LN as U10 Transformer; finish G6 then U11.',
        'configs':configs,'encoder_sources':p['encoder_sources'],'seeds':p['seeds'],
        'cohort_sha256':sha,'data_hashes':p['data_hashes'],'protected_hashes':preserved,
        'reused_seeds':[1,3],'new_seeds':[2,4,5],'search':False,'bootstrap':p['bootstrap'],
        'full_reference_rule':p['full_reference_rule'],'best_unimodal':'labs',
        'reference_scope':'Versioned manifest, not replacement of hash-pinned historical manifest.',
        'limitations':['Historically inspected validation/test; this is not a fresh confirmatory holdout.',
          'Keep original Pre-LN optimizer and BCE plateau; do not import last-round Post-LN optimization.',
          'G6 tests paired evaluability, not guaranteed positive or statistically significant gain.']})
    print(json.dumps({'event':'PLAN_LOCKED','sha256':digest(PLAN),'new_runs':3,'reused_runs':2}),flush=True)

def train():
    p=read(PLAN);check_hashes(p['protected_hashes']);torch.set_num_threads(4)
    for n in p['new_seeds']:
        folder=run_folder(n);cfg=p['configs'][f'seed{n:02d}'];sources=p['encoder_sources'][cfg['seed_label']]
        if folder.exists(): verify_run(folder);continue
        folder.mkdir(parents=True)
        write_json(folder/'config.json',cfg)
        (folder/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        write_json(folder/'environment.txt',{'python':sys.version,'torch':torch.__version__,
            'gpu':torch.cuda.get_device_name(),'env_spec_hash':'978921a8','precision':'FP32'})
        for name in ('src/training/u10_preln_mainline.py','src/models/complete_transformer_revision.py','src/training/trainer.py'):
            target=folder/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
        m={'status':'RUNNING','run_id':cfg['run_id'],'configuration_sha256':digest(folder/'config.json'),
            'plan_sha256':digest(PLAN),'cohort_sha256':p['cohort_sha256'],'encoder_sources':sources,
            'seed':cfg['seed'],'seed_label':cfg['seed_label'],'test_evaluations':0,'command':[sys.executable,*sys.argv]}
        write_json(folder/'run_manifest.json',m)
        try:
            seed_everything(cfg['seed']); model=RevisedCompleteTransformer(cfg,sources).cuda()
            loaders={s:make_feature_loader(cfg,sources,s) for s in ('train','validation')}
            seed_everything(cfg['seed']);opt,sched=optimizer_for(model,cfg)
            t=Trainer(model,opt,cfg,folder,scheduler=sched)
            ev=functools.partial(evaluate,model_id=cfg['run_id'],seed=cfg['seed'],threshold=.5)
            h=t.fit(loaders['train'],loaders['validation'],ev,prepare_epoch=lambda m,e:m.prepare_epoch(e),set_epoch=set_loader_epoch)
            vm,vp=ev(model,loaders['validation'],'cuda',False);tm,tp=ev(model,loaders['train'],'cuda',False)
            for s,pred in [('train',tp),('validation',vp)]: reconcile(pred,loaders[s].dataset.cohort,s)
            if abs(vm['AUPRC']-t.best)>1e-12: raise ValueError('Best replay mismatch')
            batch={k:v.cuda() if torch.is_tensor(v) else v for k,v in next(iter(loaders['validation'])).items()}
            att=model.attention_audit(batch).cpu().numpy();np.save(folder/'attention_audit.npy',att,allow_pickle=False)
            if att.shape[1:]!=(1,4,4,4): raise ValueError('Attention shape wrong')
            checks={'full_train_coverage':all(r['train_samples']==5416 for r in h),
                'finite':all(np.isfinite([r['train_loss'],r['validation']['loss'],r['max_preclip_grad_norm']]).all() for r in h),
                'no_skips':sum(r['amp_skips'] for r in h)==0,'above_prevalence':vm['AUPRC']>vm['prevalence']}
            if not all(checks.values()): raise ValueError(str(checks))
            vp.to_parquet(folder/'predictions.parquet',index=False);tp.to_parquet(folder/'train_predictions.parquet',index=False)
            write_json(folder/'metrics.json',{'validation':vm,'train_at_best':tm,'best_epoch':t.best_epoch,'test_evaluated':False})
            m.update(status='COMPLETE',epochs=len(h),best_epoch=t.best_epoch,validation=vm,checks=checks,
                artifacts={name:digest(folder/name) for name in ['best.ckpt','last.ckpt','history.json','metrics.json','predictions.parquet','train_predictions.parquet','attention_audit.npy']})
            write_json(folder/'run_manifest.json',m);print(json.dumps({'event':'PRELN_COMPLETE','seed':n,'validation':vm}),flush=True)
            del model,t,loaders;torch.cuda.empty_cache()
        except BaseException as error:
            m.update(status='ERROR',error=repr(error));write_json(folder/'run_manifest.json',m);raise
    check_hashes(p['protected_hashes'])

def lock_evaluation():
    p=read(PLAN);check_hashes(p['protected_hashes'])
    old=read(ROOT/'05_configs/complete_evaluation_lock.json')
    entries=[e for e in old['evaluation_runs'] if e['family'] in ('complete_concat','labs')]
    rows=[]
    for e in entries:
        folder=ROOT/e['checkpoint'];folder=folder.parent
        vm=read(folder/'metrics.json')['validation']
        rows.append({'family':e['family'],'seed':e['seed'],'run_id':e['run_id'],**{k:vm[k] for k in ('AUPRC','Brier','AUROC')}})
    for n in range(1,6):
        folder=run_folder(n);cfg,m=verify_run(folder);vm=read(folder/'metrics.json')['validation']
        entries.append({'kind':'complete','family':'complete_transformer','run_id':cfg['run_id'],'seed':cfg['seed'],
            'seed_label':cfg['seed_label'],'config':cfg,'checkpoint':rel(folder/'best.ckpt'),
            'checkpoint_sha256':digest(folder/'best.ckpt'),'run_manifest_sha256':digest(folder/'run_manifest.json')})
        rows.append({'family':'complete_transformer','seed':cfg['seed'],'run_id':cfg['run_id'],**{k:vm[k] for k in ('AUPRC','Brier','AUROC')}})
    frame=pd.DataFrame(rows);means=frame.groupby('family')[['AUPRC','Brier','AUROC']].mean()
    family=means.drop(index='labs').sort_values(['AUPRC','Brier','AUROC'],ascending=[False,True,False]).index[0]
    once(CFG/'evaluation_lock.json',{'status':'LOCKED_BEFORE_NEW_TEST','plan_sha256':digest(PLAN),
        'cohort_sha256':p['cohort_sha256'],'evaluation_runs':entries,'full_reference_family':family,
        'teacher_seed':'seed01','best_unimodal':'labs','validation_rows':rows,
        'threshold':.5,'calibration':False,'test_used_for_choice':False})
    RUN.mkdir(parents=True,exist_ok=True)
    frame.to_csv(RUN/'run_index.csv',index=False)
    print(json.dumps({'event':'EVALUATION_LOCKED','reference':family,'validation_means':means.to_dict('index')}),flush=True)

def test():
    p=read(PLAN);lock=read(CFG/'evaluation_lock.json');torch.set_num_threads(4)
    for e in lock['evaluation_runs']:
        if e['family']!='complete_transformer': continue
        out=EVAL/e['run_id']
        if out.exists(): raise FileExistsError(str(out))
        if digest(ROOT/e['checkpoint'])!=e['checkpoint_sha256']: raise ValueError('Checkpoint changed')
        cfg=e['config'];seed_everything(e['seed'])
        model=RevisedCompleteTransformer(cfg,p['encoder_sources'][e['seed_label']],load_initial=False).cuda()
        state=torch.load(ROOT/e['checkpoint'],map_location='cpu',weights_only=False);model.load_state_dict(state['model'],strict=True);del state
        loader=raw_loader(cfg,'test',test_authorized=True)
        metrics,pred=evaluate(model,loader,'cuda',False,model_id=e['run_id'],seed=e['seed'],threshold=.5)
        reconcile(pred,loader.dataset.cohort,'test');out.mkdir(parents=True)
        pred.to_parquet(out/'predictions.parquet',index=False);write_json(out/'metrics.json',{'test':metrics})
        write_json(out/'run_manifest.json',{'status':'COMPLETE','cohort_sha256':p['cohort_sha256'],
            'source_checkpoint_sha256':e['checkpoint_sha256'],'evaluation_lock_sha256':digest(CFG/'evaluation_lock.json'),
            'optimizer_updates':0,'artifacts':{f:digest(out/f) for f in ['metrics.json','predictions.parquet']}})
        print(json.dumps({'event':'TEST_EVALUATED','seed':e['seed_label'],'AUPRC':metrics['AUPRC']}),flush=True)
        del model,loader;torch.cuda.empty_cache()
    check_hashes(p['protected_hashes'])

def paired():
    p=read(PLAN);lock=read(CFG/'evaluation_lock.json');cohort,sha=verify_lineage()
    test=cohort[cohort.split.eq('test')];keys=[sample_hash(s) for s in test.sample_id];y=test.hospital_expire_flag.to_numpy()
    patients=test.subject_id.to_numpy();clusters=[np.flatnonzero(patients==s) for s in np.unique(patients)]
    probs={};rows=[];evidence={}
    def vector(y,x):
        m=binary_metrics(y,x,threshold=.5);return np.array([m[k] for k in METRICS])
    for e in lock['evaluation_runs']:
        folder=(EVAL if e['family']=='complete_transformer' else ROOT/'06_runs/complete_evaluation')/e['run_id']
        manifest=read(folder/'run_manifest.json')
        if manifest['status']!='COMPLETE' or manifest['cohort_sha256']!=sha: raise ValueError('Evaluation not current')
        for f,h in manifest['artifacts'].items():
            if digest(folder/f)!=h: raise ValueError('Evaluation changed')
        pred=pd.read_parquet(folder/'predictions.parquet')
        if not pred.sample_id_hash.is_unique or set(pred.sample_id_hash)!=set(keys) or set(pred.split)!={'test'}:
            raise ValueError('Patient pairing mismatch')
        pred=pred.set_index('sample_id_hash').loc[keys]
        if not np.array_equal(pred.label.to_numpy(),y): raise ValueError('Label mismatch')
        x=pred.probability.to_numpy();v=vector(y,x);stored=read(folder/'metrics.json')['test']
        if any(abs(v[i]-stored[k])>1e-12 for i,k in enumerate(METRICS)): raise ValueError('Metric recomputation mismatch')
        probs[e['family'],e['seed']]=x
        rows.append({'family':e['family'],'seed':e['seed'],'run_id':e['run_id'],**dict(zip(METRICS,map(float,v)))})
        evidence[rel(folder/'predictions.parquet')]=digest(folder/'predictions.parquet')
    families=('complete_concat','complete_transformer','labs');seeds=p['seeds']
    points={f:np.mean([vector(y,probs[f,s]) for s in seeds],axis=0) for f in families}
    rng=np.random.default_rng(p['bootstrap']['seed']);n=p['bootstrap']['replicates']
    draws={f:[] for f in families};discarded=0
    while len(draws['labs'])<n:
        ix=np.concatenate([clusters[i] for i in rng.integers(0,len(clusters),len(clusters))])
        if len(np.unique(y[ix]))<2: discarded+=1;continue
        for f in families: draws[f].append(np.mean([vector(y[ix],probs[f,s][ix]) for s in seeds],axis=0))
        if len(draws['labs'])%200==0: print('BOOTSTRAP',len(draws['labs']),flush=True)
    draws={k:np.array(v) for k,v in draws.items()};comparisons=[]
    for f in families[:2]:
        for j,k in enumerate(METRICS):
            diff=points[f][j]-points['labs'][j];delta=draws[f][:,j]-draws['labs'][:,j]
            effect=delta/draws['labs'][:,j] if k=='AUPRC' else delta
            comparisons.append({'complete_model':f,'best_unimodal':'labs','metric':k,'full_mean':float(points[f][j]),
                'unimodal_mean':float(points['labs'][j]),'difference_full_minus_unimodal':float(diff),
                'ci95_low':float(np.quantile(delta,.025)),'ci95_high':float(np.quantile(delta,.975)),
                'effect_size':float(diff/points['labs'][j]) if k=='AUPRC' else float(diff),
                'effect_size_definition':'relative_AUPRC_gain' if k=='AUPRC' else 'absolute_metric_difference',
                'effect_ci95_low':float(np.quantile(effect,.025)),'effect_ci95_high':float(np.quantile(effect,.975)),
                'admissions':len(y),'patient_clusters':len(clusters),'paired_seeds':5,'bootstrap_replicates':n})
    ANA.mkdir(parents=True,exist_ok=False);pd.DataFrame(rows).to_csv(ANA/'complete_test_metrics.csv',index=False)
    pd.DataFrame(comparisons).to_csv(ANA/'complete_gain_bootstrap.csv',index=False)
    np.savez(ANA/'complete_bootstrap_distributions.npz',**draws)
    frame=pd.DataFrame(rows);summary={f:{k:{'mean':float(points[f][j]),
        'sample_sd':float(frame[frame.family.eq(f)][k].std(ddof=1)),
        'patient_bootstrap_ci95':list(map(float,np.quantile(draws[f][:,j],[.025,.975])))} for j,k in enumerate(METRICS)} for f in families}
    once(ANA/'complete_statistics.json',{'status':'COMPLETE','summary':summary,'paired_comparisons':comparisons,
        'admissions':len(y),'patient_clusters':len(clusters),'deaths':int(y.sum()),'cohort_sha256':sha,
        'raw_test_metrics':rows,'bootstrap':p['bootstrap'],'discarded_single_class_draws':discarded,
        'evidence_sha256':evidence,'test_used_for_selection':False})
    family=lock['full_reference_family'];entries=[e for e in lock['evaluation_runs'] if e['family']==family]
    once(CFG/'full_reference_manifest.json',{'status':'FROZEN','step':82,'version':VERSION,'family':family,
        'current_u10_transformer':'1-layer Pre-LN frozen encoders CLS d128 heads4 FF256',
        'cohort_sha256':sha,'selection_split':'validation','five_seed_models':entries,
        'all_complete_models':[e for e in lock['evaluation_runs'] if e['kind']=='complete'],
        'operational_teacher':next(e for e in entries if e['seed_label']=='seed01'),
        'full_input_main_performance':summary[family],'full_input_per_seed_metrics':[r for r in rows if r['family']==family],
        'evaluation_lock_sha256':digest(CFG/'evaluation_lock.json'),'data_hashes':p['data_hashes'],
        'complete_gain_bootstrap_sha256':digest(ANA/'complete_gain_bootstrap.csv'),
        'complete_statistics_sha256':digest(ANA/'complete_statistics.json'),
        'future_RPD_denominators':'Same frozen reference seed and split, full-input metric; aggregate after seed-matched calculations.',
        'future_teacher_and_fragility_version':'Use this versioned manifest; do not read the historical root manifest for current mainline.',
        'modality_order':['cxr','ecg','labs'],'availability_mask':'111','prediction_threshold':.5,
        'limitations':p['limitations'],'uncertainty_scope':'Patient-cluster percentile bootstrap conditional on five fitted seeds; not a probability ensemble.'})
    check_hashes(p['protected_hashes'])
    once(ROOT/'05_configs/current_u10_reference.json',{'version':VERSION,'manifest':rel(CFG/'full_reference_manifest.json'),
        'sha256':digest(CFG/'full_reference_manifest.json'),'historical_reference_preserved':'05_configs/full_reference_manifest.json'})
    once(AUD/'step82_acceptance.json',{'status':'PASS','gate':'G6','step':82,'paired_evaluable':True,
        'admissions':len(y),'patient_clusters':len(clusters),'deaths':int(y.sum()),'models':families,'seeds':seeds,
        'cohort_sha256':sha,'paired_comparisons':comparisons,'full_reference_manifest':rel(CFG/'full_reference_manifest.json'),
        'full_reference_sha256':digest(CFG/'full_reference_manifest.json'),
        'gain_interpretation':'Positive point gain is not proof when CI crosses zero; limited test deaths and existing seed variability retained.',
        'old_artifacts_unchanged':True,'may_enter_u11':True})
    print(json.dumps({'event':'G6_PASS','summary':summary,'AP_comparisons':[r for r in comparisons if r['metric']=='AUPRC']}),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['initialize','train','lock_evaluation','test','paired'])
    globals()[a.parse_args().action]()
