"""Step73 train queue and separately authorized, post-lock test evaluation."""
import argparse,gc,json,os,subprocess,sys,time
import numpy as np
import pandas as pd
import torch
from src.data.features_checks import ROOT
from src.data.tri_modal_dataset import sample_hash
from src.evaluation.evaluator import evaluate,binary_metrics
from src.training.trainer import write_json
from src.training.ecg_filter_loader import digest
from src.training.unimodal_locked import read_plan,verify_completed,build_model,make_loader
from src.utils.seed import seed_everything

VALIDATION_LOCK=ROOT/'01_inventory/u09/step73_validation_lock.json'

def check_predictions(entry,frame,split,cohort):
    expected=cohort[cohort.split.eq(split)].copy()
    expected['sample_id_hash']=expected.sample_id.map(sample_hash)
    expected=expected.set_index('sample_id_hash')
    if len(frame)!=len(expected) or frame.sample_id_hash.duplicated().any() or set(frame.sample_id_hash)!=set(expected.index):
        raise ValueError('Prediction key coverage mismatch')
    if not np.array_equal(frame.label.to_numpy(),expected.loc[frame.sample_id_hash,'hospital_expire_flag'].to_numpy()):
        raise ValueError('Prediction labels do not match frozen cohort')
    if set(frame.split)!={split} or set(frame.seed)!={entry['seed']} or set(frame.model_id)!={entry['run_id']}:
        raise ValueError('Prediction metadata mismatch')
    if set(frame.modality_mask)!={{'cxr':'100','ecg':'010','labs':'001'}[entry['modality']]}:
        raise ValueError('Prediction modality mask mismatch')
    return binary_metrics(frame.label,frame.probability)

def freeze_validation(plan,sha):
    cohort=pd.read_parquet(ROOT/'02_cohort/cohort_index_v1.parquet')
    rows=[];hashes={}
    for e in plan['runs']:
        cfg,m=verify_completed(plan,e);run=ROOT/'06_runs'/e['run_id']
        frame=pd.read_parquet(run/'predictions.parquet')
        scores=check_predictions(e,frame,'validation',cohort)
        for key in ['AUROC','AUPRC','F1','Sensitivity','Specificity','Brier']:
            if abs(scores[key]-m['validation'][key])>1e-12:raise ValueError('Saved validation metric mismatch')
        rows.append(dict(modality=e['modality'],run_id=e['run_id'],seed=e['seed'],**m['validation']))
        hashes[e['run_id']]={n:digest(run/n) for n in ['config.yaml','run_manifest.json','best.ckpt','predictions.parquet','metrics.json','history.json']}
    table=pd.DataFrame(rows)
    if table.groupby('modality').size().to_dict()!={'cxr':5,'ecg':5,'labs':5}:raise ValueError('Missing modality seeds')
    means=table.groupby('modality')[['AUPRC','Brier','AUROC']].mean().reset_index()
    chosen=means.sort_values(['AUPRC','Brier','AUROC','modality'],ascending=[False,True,False,True]).iloc[0].modality
    body=dict(status='FROZEN_BEFORE_TEST',plan_sha256=sha,training_runs=15,run_artifact_hashes=hashes,
        selected_modality=str(chosen),selection='Mean validation AUPRC over all five fixed seeds',
        validation_means=means.to_dict('records'),test_evaluations_at_lock=0)
    if VALIDATION_LOCK.exists():
        if json.loads(VALIDATION_LOCK.read_text())!=body:raise ValueError('Frozen validation selection changed')
    else:write_json(VALIDATION_LOCK,body)
    return body

def train_all(plan,sha):
    for i,e in enumerate(plan['runs'],1):
        run=ROOT/'06_runs'/e['run_id']
        if not run.exists():
            if e['reuse_seed01']:raise RuntimeError('Selected seed01 missing')
            env=dict(os.environ,PYTHONHASHSEED=str(e['seed']),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            subprocess.run([sys.executable,'-B','-u','-m','src.training.run_unimodal_locked',
                '--run-id',e['run_id'],'--plan-sha',sha],cwd=ROOT,env=env,check=True)
        _,m=verify_completed(plan,e)
        print(json.dumps(dict(step73_training_complete=i,total=15,run_id=e['run_id'],
            validation_AUPRC=m['validation']['AUPRC'],reused=e['reuse_seed01'])),flush=True)
    lock=freeze_validation(plan,sha)
    print(json.dumps(dict(step73_training='COMPLETE',validation_selected_modality=lock['selected_modality'],
        test_evaluated=False,validation_lock_sha256=digest(VALIDATION_LOCK))),flush=True)

def evaluate_all(plan,sha):
    if not VALIDATION_LOCK.exists():raise RuntimeError('All training and validation selection must be frozen first')
    lock=freeze_validation(plan,sha);lock_sha=digest(VALIDATION_LOCK)
    cohort=pd.read_parquet(ROOT/'02_cohort/cohort_index_v1.parquet')
    rows=[];torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    for i,e in enumerate(plan['runs'],1):
        config,manifest=verify_completed(plan,e);run=ROOT/'06_runs'/e['run_id']
        meta_path=run/'step73_evaluation_manifest.json'
        pred_path=run/'test_predictions.parquet';metrics_path=run/'test_metrics.json'
        if meta_path.exists():
            meta=json.loads(meta_path.read_text())
            if meta['status']!='COMPLETE' or meta['plan_sha256']!=sha or meta['validation_lock_sha256']!=lock_sha:
                raise ValueError('Existing test evaluation provenance mismatch')
            for name,value in meta['artifacts'].items():
                if digest(run/name)!=value:raise ValueError('Existing evaluation changed')
            if meta['checkpoint_sha256']!=digest(run/'best.ckpt'):raise ValueError('Evaluated checkpoint changed')
        else:
            if pred_path.exists() or metrics_path.exists():raise FileExistsError('Partial test evaluation requires investigation')
            seed_everything(e['seed']);checkpoint_sha=digest(run/'best.ckpt')
            # Only load the locally trained checkpoint whose hash was frozen before test access.
            if checkpoint_sha!=lock['run_artifact_hashes'][e['run_id']]['best.ckpt']:
                raise ValueError('Best checkpoint changed after validation selection')
            model=build_model(e['modality'],config).cuda()
            state=torch.load(run/'best.ckpt',map_location='cpu',weights_only=False)
            if state['config']!=config:raise ValueError('Checkpoint configuration mismatch')
            model.load_state_dict(state['model'],strict=True);del state
            loader=make_loader(e['modality'],config,'test',test_authorized=True)
            started=time.perf_counter()
            metric,frame=evaluate(model,loader,'cuda',bool(config['amp']),
                model_id=e['run_id'],seed=e['seed'],threshold=config['prediction_threshold'])
            check_predictions(e,frame,'test',cohort)
            if digest(run/'best.ckpt')!=checkpoint_sha:raise ValueError('Evaluation mutated checkpoint')
            frame.to_parquet(pred_path,index=False)
            write_json(metrics_path,dict(test=metric,evaluated_checkpoint='best.ckpt',
                prediction_unit='admission',selection_use=False,threshold=config['prediction_threshold']))
            meta=dict(status='COMPLETE',run_id=e['run_id'],step=73,plan_sha256=sha,
                validation_lock_sha256=lock_sha,checkpoint_sha256=checkpoint_sha,
                source_hashes=plan['source_hashes'],test_evaluations=1,training_test_evaluations=0,
                threshold_fitted_on_test=False,test_selection=False,elapsed_seconds=time.perf_counter()-started,
                test_metrics=metric,artifacts={p.name:digest(p) for p in [pred_path,metrics_path]})
            write_json(meta_path,meta)
            del model,loader,frame;gc.collect();torch.cuda.empty_cache()
        test=json.loads(metrics_path.read_text())['test']
        frame=pd.read_parquet(pred_path);recomputed=check_predictions(e,frame,'test',cohort)
        for key in ['AUROC','AUPRC','F1','Sensitivity','Specificity','Brier']:
            if abs(test[key]-recomputed[key])>1e-12:raise ValueError('Saved test metric mismatch')
        record={**e,'status':'COMPLETE','selected_recipe_source':plan['models'][e['modality']]['source_run_id'],
            'run_directory':f'06_runs/{e["run_id"]}',
            'best_checkpoint':f'06_runs/{e["run_id"]}/best.ckpt',
            'validation_predictions':f'06_runs/{e["run_id"]}/predictions.parquet',
            'test_predictions':f'06_runs/{e["run_id"]}/test_predictions.parquet',
            'prediction_unit':'admission_patient_clustered_for_CI',
            'epochs':manifest['epochs'],'best_epoch':manifest['best_epoch'],
            'training_test_evaluations':0,'final_test_evaluations':1,
            'amp_skips':manifest['acceptance']['total_amp_skips'],'amp_enabled':config['amp'],
            'best_checkpoint_sha256':digest(run/'best.ckpt'),
            'validation_predictions_sha256':digest(run/'predictions.parquet'),
            'test_predictions_sha256':digest(pred_path),
            'training_manifest_sha256':digest(run/'run_manifest.json'),
            'evaluation_manifest_sha256':digest(meta_path),'plan_sha256':sha}
        for prefix,scores in [('validation',manifest['validation']),('test',test)]:
            record.update({prefix+'_'+k:scores[k] for k in ['loss','AUROC','AUPRC','F1','Sensitivity','Specificity','Brier','prevalence','n','positives']})
        rows.append(record)
        print(json.dumps(dict(step73_test_complete=i,total=15,run_id=e['run_id'])),flush=True)
    read_plan(sha)
    table=pd.DataFrame(rows);target=ROOT/'06_runs/run_index.csv'
    if target.exists():raise FileExistsError('Historical run_index.csv must not be overwritten')
    if len(table)!=15 or table.run_id.nunique()!=15 or table.groupby('modality').seed.nunique().to_dict()!={'cxr':5,'ecg':5,'labs':5}:
        raise ValueError('Five-seed coverage incomplete')
    table.to_csv(target,index=False)
    write_json(ROOT/'01_inventory/u09/step73_acceptance.json',dict(step=73,status='PASS',
        runs=15,models=3,seeds_per_model=5,new_runs=12,reused_selected_seed01=3,
        plan_sha256=sha,run_index_sha256=digest(target),validation_lock_sha256=lock_sha,
        validation_selected_modality=lock['selected_modality'],
        validation_predictions_per_run=int(table.validation_n.iloc[0]),test_predictions_per_run=int(table.test_n.iloc[0]),
        training_test_evaluations=0,test_tuning=False,
        scope='Complete five-seed fits and held-out predictions. Statistical stability and CI are summarized in step74.'))
    print(json.dumps(dict(step73='PASS',runs=15,index=str(target))),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan-sha',required=True)
    p.add_argument('--phase',choices=['train','evaluate'],required=True);a=p.parse_args()
    plan=read_plan(a.plan_sha)
    if a.phase=='train':train_all(plan,a.plan_sha)
    else:evaluate_all(plan,a.plan_sha)

if __name__=='__main__':main()
