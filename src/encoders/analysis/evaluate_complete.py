"""U10/81-82: locked real-GT test evaluation, paired patient bootstrap, reference.

All family/strategy/checkpoint choices are frozen BEFORE test predictions exist.
The five-seed statistic is the mean of seed-specific metrics, not an ensemble.
"""
import argparse,json,time,sys
from pathlib import Path
import numpy as np,pandas as pd,torch,yaml
from src.data.features_checks import ROOT,digest,verify_lineage
from src.data.tri_modal_dataset import sample_hash
from src.training.trainer import write_json
from src.training.run_temporal_labs import once
from src.training.complete_locked import PLAN,RUN_ROOT,AUDIT,read_plan,require_step,config_for
from src.training.run_complete import raw_loader,reconcile
from src.training.temporal_imaging_locked import make_loader as unimodal_loader
from src.training.unimodal_locked import build_model
from src.models.complete_baselines import CompleteBaseline
from src.evaluation.evaluator import evaluate,binary_metrics
from src.analysis.select_complete import verified_run
from src.utils.seed import seed_everything

LOCK=ROOT/'05_configs/complete_evaluation_lock.json'
EVAL_ROOT=ROOT/'06_runs/complete_evaluation'
GAIN=ROOT/'07_analysis/complete_gain_bootstrap.csv'
STATS=ROOT/'07_analysis/complete_statistics.json'
METRICS=('AUPRC','AUROC','F1','Sensitivity','Specificity','Brier')

def freeze_evaluation():
    plan=read_plan(check_initial_artifacts=True);require_step(80)
    if LOCK.exists():raise FileExistsError('Test selection is already locked')
    index_path=RUN_ROOT/'run_index.csv';frame=pd.read_csv(index_path)
    single=json.loads((ROOT/'07_analysis/unimodal_g3_statistics.json').read_text())
    best=single['best_unimodal_by_locked_validation_rule']
    family_mean=frame.groupby('family')[['validation_AUPRC','validation_Brier','validation_AUROC']].mean().reset_index()
    family_mean=family_mean.sort_values(['validation_AUPRC','validation_Brier','validation_AUROC','family'],ascending=[False,True,False,True])
    reference=str(family_mean.iloc[0].family)
    entries=[]
    for row in frame.to_dict('records'):
        run=RUN_ROOT/row['run_id'];cfg=yaml.safe_load((run/'config.yaml').read_text())
        _,m=verified_run(cfg)
        entries.append({'kind':'complete','family':row['family'],'run_id':row['run_id'],
            'seed':int(row['seed']),'seed_label':row['seed_label'],'config':cfg,
            'checkpoint':str((run/'best.ckpt').relative_to(ROOT)).replace('\\','/'),
            'checkpoint_sha256':digest(run/'best.ckpt'),'run_manifest_sha256':digest(run/'run_manifest.json')})
    for n in range(1,6):
        source=plan['encoder_sources'][f'seed{n:02d}'][best]
        entries.append({'kind':'unimodal','family':best,'run_id':source['run_id'],'seed':source['seed'],
            'seed_label':f'seed{n:02d}','config':source['config'],'checkpoint':source['checkpoint'],
            'checkpoint_sha256':source['checkpoint_sha256'],'run_manifest_sha256':source['manifest_sha256']})
    result={'status':'LOCKED_BEFORE_TEST','recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'plan_sha256':digest(PLAN),'cohort_sha256':plan['cohort_sha256'],'run_index_sha256':digest(index_path),
        'best_unimodal':best,'full_reference_family':reference,'operational_teacher_seed_label':'seed01',
        'family_validation_means':family_mean.to_dict('records'),'evaluation_runs':entries,
        'test_used_for_any_choice':False,'threshold':.5,'calibration_fit':False}
    once(LOCK,json.dumps(result,indent=2));print(json.dumps({'status':'EVALUATION_LOCKED','reference':reference,'unimodal':best,'evaluation_lock_sha256':digest(LOCK)}),flush=True)

def test_evaluation(expected_sha):
    plan=read_plan();require_step(80);lock=json.loads(LOCK.read_text())
    if expected_sha is None or digest(LOCK)!=expected_sha:raise ValueError('The pre-test lock SHA must be supplied explicitly')
    if lock['plan_sha256']!=digest(PLAN):raise ValueError('Evaluation lock belongs to another plan')
    EVAL_ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    artifacts={}
    for entry in lock['evaluation_runs']:
        if digest(LOCK)!=expected_sha:raise ValueError('Pre-test choices changed during evaluation')
        out=EVAL_ROOT/entry['run_id']
        if out.exists():
            existing=json.loads((out/'run_manifest.json').read_text())
            if existing['status']!='COMPLETE' or existing['evaluation_lock_sha256']!=expected_sha:
                raise ValueError('Existing test evaluation is incomplete or stale')
            for file,sha in existing['artifacts'].items():
                if digest(out/file)!=sha:raise ValueError('Frozen test artifact changed')
            artifacts[entry['run_id']]=digest(out/'run_manifest.json');continue
        checkpoint=ROOT/entry['checkpoint']
        if digest(checkpoint)!=entry['checkpoint_sha256']:raise ValueError('Locked test checkpoint changed')
        cfg=entry['config'];seed_everything(entry['seed'])
        if entry['kind']=='complete':
            model=CompleteBaseline(cfg,plan['encoder_sources'][entry['seed_label']],load_initial=False).cuda()
            loader=raw_loader(cfg,'test',test_authorized=True);amp=False
        else:
            model=build_model(entry['family'],cfg).cuda()
            loader=unimodal_loader(entry['family'],cfg,'test',test_authorized=True);amp=cfg['amp']
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model'],strict=True);del state
        metrics,pred=evaluate(model,loader,'cuda',amp,model_id=entry['run_id'],seed=entry['seed'],threshold=.5)
        gt={sample_hash(s):int(y) for s,y in zip(loader.dataset.cohort.sample_id,loader.dataset.cohort.hospital_expire_flag)}
        if len(pred)!=len(gt) or not pred.sample_id_hash.is_unique or set(pred.sample_id_hash)!=set(gt):raise ValueError('Test key mismatch')
        if any(gt[k]!=int(y) for k,y in zip(pred.sample_id_hash,pred.label)):raise ValueError('Test GT mismatch')
        expected_mask='111' if entry['kind']=='complete' else {'cxr':'100','ecg':'010','labs':'001'}[entry['family']]
        if set(pred.modality_mask)!={expected_mask} or set(pred.split)!={'test'}:raise ValueError('Test mask/split mismatch')
        out.mkdir();pred.to_parquet(out/'predictions.parquet',index=False)
        write_json(out/'metrics.json',{'test':metrics,'threshold':.5,'calibration_fit':False})
        write_json(out/'run_manifest.json',{'status':'COMPLETE','run_type':'evaluation_only_no_optimizer',
            'evaluation_reference':'real_gt','run_id':entry['run_id'],'family':entry['family'],'seed':entry['seed'],
            'cohort_sha256':plan['cohort_sha256'],'source_checkpoint':entry['checkpoint'],
            'source_checkpoint_sha256':entry['checkpoint_sha256'],'evaluation_lock_sha256':expected_sha,
            'command':[sys.executable,*sys.argv],
            'test_used_for_selection':False,'artifacts':{name:digest(out/name) for name in ['metrics.json','predictions.parquet']}})
        artifacts[entry['run_id']]=digest(out/'run_manifest.json')
        print(json.dumps({'event':'locked_test_evaluation','run_id':entry['run_id'],'test':metrics}),flush=True)
        del model,loader;torch.cuda.empty_cache()
    if digest(LOCK)!=expected_sha:raise ValueError('Pre-test choices changed during evaluation')
    once(EVAL_ROOT/'evaluation_manifest.json',json.dumps({'status':'COMPLETE','evaluation_lock_sha256':expected_sha,
        'cohort_sha256':plan['cohort_sha256'],'runs':artifacts,'optimizer_updates':0},indent=2))

def vector(labels,probabilities):
    result=binary_metrics(labels,probabilities,threshold=.5)
    return np.asarray([result[k] for k in METRICS],dtype=np.float64)

def bootstrap():
    plan=read_plan();require_step(80);lock=json.loads(LOCK.read_text())
    evaluation=json.loads((EVAL_ROOT/'evaluation_manifest.json').read_text())
    if evaluation['status']!='COMPLETE' or evaluation['evaluation_lock_sha256']!=digest(LOCK):raise ValueError('Test evidence incomplete')
    if GAIN.exists() or STATS.exists():raise FileExistsError('Do not overwrite paired statistics')
    cohort,sha=verify_lineage();test=cohort[cohort.split.eq('test')].copy()
    keys=[sample_hash(s) for s in test.sample_id];labels=test.hospital_expire_flag.to_numpy()
    patient_ids=test.subject_id.to_numpy();patients=np.unique(patient_ids)
    clusters=[np.flatnonzero(patient_ids==patient) for patient in patients]
    probabilities={};raw_rows=[];evidence={}
    for entry in lock['evaluation_runs']:
        out=EVAL_ROOT/entry['run_id'];manifest=json.loads((out/'run_manifest.json').read_text())
        if digest(out/'run_manifest.json')!=evaluation['runs'][entry['run_id']]:raise ValueError('Test manifest changed')
        path=out/'predictions.parquet'
        if digest(path)!=manifest['artifacts']['predictions.parquet']:raise ValueError('Test prediction bytes changed')
        pred=pd.read_parquet(path).set_index('sample_id_hash').loc[keys]
        if len(pred)!=len(test) or not np.array_equal(pred.label.to_numpy(),labels):raise ValueError('Patient pairing mismatch')
        p=pred.probability.to_numpy();v=vector(labels,p)
        stored=json.loads((out/'metrics.json').read_text())['test']
        if any(abs(float(v[i])-stored[metric])>1e-12 for i,metric in enumerate(METRICS)):
            raise ValueError('Frozen test metrics fail independent raw-probability recomputation')
        probabilities[(entry['family'],entry['seed'])]=p
        raw_rows.append({'family':entry['family'],'run_id':entry['run_id'],'seed':entry['seed'],
            **{metric:float(v[i]) for i,metric in enumerate(METRICS)},
            'mean_probability':float(p.mean()),'prevalence':float(labels.mean())})
        evidence[str(path.relative_to(ROOT)).replace('\\','/')]=digest(path)
    families=('complete_concat','complete_transformer');seeds=plan['seeds'];best=lock['best_unimodal']
    point={f:np.mean([vector(labels,probabilities[(f,s)]) for s in seeds],axis=0) for f in (*families,best)}
    rng=np.random.default_rng(plan['bootstrap']['seed']);n=plan['bootstrap']['replicates']
    draws={f:np.empty((n,len(METRICS)),dtype=np.float64) for f in (*families,best)}
    relative_ap={f:np.empty(n,dtype=np.float64) for f in families}
    discarded=0;done=0
    while done<n:
        selection=rng.integers(0,len(patients),size=len(patients));rows=np.concatenate([clusters[i] for i in selection])
        y=labels[rows]
        if len(np.unique(y))<2:
            discarded+=1
            if discarded>n:raise ValueError('Too many single-class cluster draws')
            continue
        for family in (*families,best):
            draws[family][done]=np.mean([vector(y,probabilities[(family,s)][rows]) for s in seeds],axis=0)
        for family in families:relative_ap[family][done]=(draws[family][done,0]-draws[best][done,0])/draws[best][done,0]
        done+=1
        if done%200==0:print(json.dumps({'event':'paired_patient_bootstrap','completed':done,'target':n}),flush=True)
    rows=[]
    for family in families:
        difference=point[family]-point[best];draw_difference=draws[family]-draws[best]
        for j,metric in enumerate(METRICS):
            low,high=np.quantile(draw_difference[:,j],[.025,.975])
            effect=(difference[j]/point[best][j] if metric=='AUPRC' else difference[j])
            rows.append({'complete_model':family,'best_unimodal':best,'metric':metric,
                'full_mean':float(point[family][j]),'unimodal_mean':float(point[best][j]),
                'difference_full_minus_unimodal':float(difference[j]),'ci95_low':float(low),'ci95_high':float(high),
                'effect_size':float(effect),'effect_size_definition':'relative_AUPRC_gain' if metric=='AUPRC' else 'absolute_metric_difference',
                'effect_ci95_low':float(np.quantile(relative_ap[family],.025)) if metric=='AUPRC' else float(low),
                'effect_ci95_high':float(np.quantile(relative_ap[family],.975)) if metric=='AUPRC' else float(high),
                'higher_is_better':metric not in ('Brier','loss'),'patient_clusters':len(patients),'admissions':len(test),
                'paired_seeds':5,'bootstrap_replicates':n,'bootstrap_seed':plan['bootstrap']['seed'],
                'cohort_sha256':sha,'test_selection':False})
    pd.DataFrame(rows).to_csv(GAIN,index=False)
    raw_path=ROOT/'07_analysis/complete_test_metrics.csv';pd.DataFrame(raw_rows).to_csv(raw_path,index=False)
    distribution_path=ROOT/'07_analysis/complete_bootstrap_distributions.npz'
    np.savez(distribution_path,**{family:draws[family] for family in draws})
    summaries={}
    for family in (*families,best):
        group=pd.DataFrame(raw_rows);group=group[group.family.eq(family)]
        summaries[family]={metric:{'mean':float(point[family][j]),'sample_sd':float(group[metric].std(ddof=1)),
            'patient_bootstrap_ci95':list(map(float,np.quantile(draws[family][:,j],[.025,.975])))} for j,metric in enumerate(METRICS)}
    result={'status':'COMPLETE','cohort_sha256':sha,'raw_test_metrics':raw_rows,'summary':summaries,
        'paired_comparisons':rows,'best_unimodal':best,'full_reference_family':lock['full_reference_family'],
        'bootstrap':{**plan['bootstrap'],'discarded_single_class_draws':discarded},
        'confidence_scope':'Patient-cluster resampling conditional on these five fitted seeds and this held-out split; mean of per-seed metrics, not a probability ensemble.',
        'admissions':len(test),'patient_clusters':len(patients),'prevalence':float(labels.mean()),
        'test_used_for_any_choice':False,'evidence_sha256':evidence,
        'outputs_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in [GAIN,raw_path,distribution_path]}}
    once(STATS,json.dumps(result,indent=2,allow_nan=False))
    once(AUDIT/'step81_acceptance.json',json.dumps({'status':'PASS','step':81,'same_test_patient_pairing':True,
        'cohort_sha256':sha,'difference_ci_effect_size_present':True,'statistics_sha256':digest(STATS),
        'complete_gain_bootstrap_sha256':digest(GAIN),'test_selection':False},indent=2))
    print(json.dumps({'status':'STEP81_PASS','comparisons':rows}),flush=True)

def freeze_reference():
    plan=read_plan();require_step(81);lock=json.loads(LOCK.read_text());statistics=json.loads(STATS.read_text())
    family=lock['full_reference_family'];entries=[e for e in lock['evaluation_runs'] if e['family']==family]
    teacher=next(e for e in entries if e['seed_label']=='seed01')
    manifest={'status':'FROZEN','step':82,'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'cohort_sha256':plan['cohort_sha256'],'family':family,'selection_split':'validation',
        'selection_locked_before_test':True,'evaluation_lock_sha256':digest(LOCK),
        'operational_teacher':teacher,'five_seed_models':entries,'full_input_main_performance':statistics['summary'][family],
        'full_input_per_seed_metrics':[r for r in statistics['raw_test_metrics'] if r['family']==family],
        'future_RPD_denominators':'Use the full-input raw metric of the same frozen reference seed and evaluation split; aggregate only after seed-matched calculations.',
        'future_teacher_and_fragility_version':'Use this manifest and its checkpoint/data/source hashes; do not silently substitute a later model.',
        'modality_order':['cxr','ecg','labs'],'availability_mask':'111','prediction_threshold':.5,
        'preprocessing_hashes':plan['data_hashes'],'source_hashes':plan['source_hashes'],
        'complete_statistics_sha256':digest(STATS),'complete_gain_bootstrap_sha256':digest(GAIN),
        'uncertainty_scope':statistics['confidence_scope'],
        'limitations':['Previously observed historical test results were not erased by retraining; no new test-set tuning or calibration is performed.',
            'A positive point difference alone does not prove complementarity; interpret the paired 95% CI.',
            'Frozen reference is not a claim that probabilities are calibrated or clinically deployable.']}
    path=ROOT/'05_configs/full_reference_manifest.json'
    once(path,json.dumps(manifest,indent=2,allow_nan=False))
    once(AUDIT/'step82_acceptance.json',json.dumps({'status':'PASS','step':82,
        'full_reference_manifest_sha256':digest(path),'family':family,'teacher_run_id':teacher['run_id']},indent=2))
    print(json.dumps({'status':'STEP82_PASS','family':family,'teacher':teacher['run_id']}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze_evaluation','test_evaluation','bootstrap','freeze_reference'])
    parser.add_argument('--lock-sha')
    args=parser.parse_args()
    if args.action=='test_evaluation':test_evaluation(args.lock_sha)
    else:globals()[args.action]()
