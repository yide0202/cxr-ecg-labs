"""P1-13: fixed models, new mask assignments; no training or selection.

Rates are admission-level missingness. Each metric is evaluated after gathering
one logit per admission from the original seven-combination forward predictions.
Patient-bootstrap uncertainty and ten-mask-seed empirical variability stay separate.
"""
from pathlib import Path
import argparse, json, hashlib, sys, traceback, datetime
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from threadpoolctl import threadpool_limits
from reuse_core import missing_rate_masks, mask_digest, COMBINATIONS, weighted_metrics, METRICS, patient_cluster_counts, select_rate_logits
from p113_common import R,sha,read_json,write_json,verify_lock,guard

MODEL_SEEDS=tuple(range(20260904,20260909))
MASK_SEEDS=tuple(range(1001,1011))
RATES=(.1,.3,.5,.7,.9)
TARGET_METRICS=('AUPRC','AUROC','Brier')
METRIC_INDEX=[METRICS.index(m) for m in TARGET_METRICS]
BASE_MASK_SEED=20260904
BOOTSTRAP_SEED=20260908
BOOTSTRAP_REPLICATES=2000

def require(ok,message):
    if not ok:raise RuntimeError(message)

def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:np.array(z[k],copy=True) for k in z.files}

def event(stage,**kwargs):
    print(json.dumps(dict(stage=stage,**kwargs),ensure_ascii=False,allow_nan=False),flush=True)

def codes_for(mask):
    return np.asarray([''.join(str(int(v)) for v in row) for row in mask],dtype='U3')

def mixed_logits(logit_matrix,codes):
    require(logit_matrix.shape==(7,len(codes)),'Seven-combination logit shape mismatch')
    lookup={c:i for i,c in enumerate(COMBINATIONS)}
    require(set(codes).issubset(lookup),'Invalid selected combination')
    ix=np.fromiter((lookup[c] for c in codes),dtype=np.int64,count=len(codes))
    selected=select_rate_logits({code:logit_matrix[i] for i,code in enumerate(COMBINATIONS)},codes)
    require(np.array_equal(selected,logit_matrix[ix,np.arange(len(codes))]),'Original gathering implementation mismatch')
    return selected

def score(y,logits):
    p=expit(np.asarray(logits,dtype=np.float64))
    vals=weighted_metrics(y,p,np.ones(len(y)),logits=logits)[0]
    official=np.asarray([average_precision_score(y,p),roc_auc_score(y,p),brier_score_loss(y,p)])
    err=float(np.abs(vals[METRIC_INDEX]-official).max())
    require(err<1e-10,'Original metric function differs from sklearn')
    return dict(zip(METRICS,[float(v) for v in vals])),p,err

def row_one(frame,**filters):
    x=frame
    for k,v in filters.items():x=x[x[k].eq(v)]
    require(len(x)==1,'Reference row not unique '+str(filters))
    return x.iloc[0]

def baseline(c,keys,y,original,matrices,bundles):
    per_seed_reference=pd.read_csv(R/'inputs/original_metrics_each_seed.csv')
    summary_reference=pd.read_csv(R/'inputs/original_metrics_mean_and_patient_ci.csv')
    published_figure=pd.read_csv(R/'inputs/figure4_source_data.csv')
    require(len(published_figure)==15,'Figure4 source must contain three metrics by five rates')
    reference_boot=load_npz(R/'inputs/original_patient_bootstrap.npz')
    patients,inverse,counts,weights,rejected=patient_cluster_counts(y,c.subject_id.to_numpy(),replicates=BOOTSTRAP_REPLICATES,seed=BOOTSTRAP_SEED)
    require(np.array_equal(patients,reference_boot['patient_ids']),'Original bootstrap patient IDs differ')
    require(np.array_equal(inverse,reference_boot['admission_patient_index']),'Original bootstrap cluster membership differs')
    require(np.array_equal(counts,reference_boot['patient_counts']),'Original bootstrap count draws not exactly reproduced')
    boots=np.zeros((len(RATES),5,BOOTSTRAP_REPLICATES,3),dtype=np.float64)
    rows=[];seedrows=[];maskrows=[];max_point_err=0.;max_ci_err=0.;max_sklearn_err=0.
    for ri,rate in enumerate(RATES):
        condition=f'rate_{rate:.1f}';mask=missing_rate_masks(keys,rate,seed=BASE_MASK_SEED)
        require(np.array_equal(mask,original[condition]),'Original mask not reproducible: '+condition)
        codes=codes_for(mask);points=[]
        for code in COMBINATIONS:
            sel=codes==code
            maskrows.append(dict(mask_seed=BASE_MASK_SEED,rate=rate,combination=code,admissions=int(sel.sum()),patients=int(c.loc[sel,'subject_id'].nunique()),deaths=int(y[sel].sum()),proportion=float(sel.mean())))
        for si,seed in enumerate(MODEL_SEEDS):
            logits=mixed_logits(matrices[seed],codes)
            require(np.array_equal(logits,bundles[seed][condition]),'Original rate logits not reproduced: '+str(seed)+' '+condition)
            values,p,err=score(y,logits);max_sklearn_err=max(max_sklearn_err,err)
            expected=row_one(per_seed_reference,method='proposed',condition=condition,seed=seed)
            for metric in METRICS:
                err=abs(values[metric]-float(expected[metric]));max_point_err=max(max_point_err,err)
                require(err<1e-10,'Original seed metric changed: '+metric)
            seedrows.append(dict(mask_seed=BASE_MASK_SEED,model_seed=seed,rate=rate,**values))
            points.append([values[m] for m in TARGET_METRICS])
            for start in range(0,BOOTSTRAP_REPLICATES,128):
                boots[ri,si,start:start+128]=weighted_metrics(y,p,weights[start:start+128],logits=logits)[:,METRIC_INDEX]
        point=np.mean(points,axis=0);draws=boots[ri].mean(axis=0);lo,hi=np.quantile(draws,[.025,.975],axis=0)
        for mi,metric in enumerate(TARGET_METRICS):
            expected=row_one(summary_reference,method='proposed',condition=condition,metric=metric)
            err=max(abs(point[mi]-float(expected.mean_5_seeds)),abs(lo[mi]-float(expected.ci_low)),abs(hi[mi]-float(expected.ci_high)))
            max_ci_err=max(max_ci_err,err);require(err<1e-10,'Original Figure4 point/CI changed: '+condition+' '+metric)
            published=row_one(published_figure,affected_fraction=rate,metric=metric)
            require(max(abs(point[mi]-published['mean']),abs(lo[mi]-published.ci_low),abs(hi[mi]-published.ci_high))<1e-10,'Published Figure4 point/CI mismatch')
            rows.append(dict(rate=rate,metric=metric,mask_seed=BASE_MASK_SEED,mean_5_models=float(point[mi]),model_sample_sd=float(np.std(points,axis=0,ddof=1)[mi]),ci_low=float(lo[mi]),ci_high=float(hi[mi]),source_mean=float(expected.mean_5_seeds),source_ci_low=float(expected.ci_low),source_ci_high=float(expected.ci_high),absolute_max_error=err,bootstrap_replicates=BOOTSTRAP_REPLICATES,bootstrap_seed=BOOTSTRAP_SEED,uncertainty='patient_cluster_conditional_on_original_fixed_mask',patient_count=len(patients),admissions=len(c)))
        event('baseline_rate_reproduced',rate=rate,missing_admissions=int((codes!='111').sum()))
    out=R/'statistics'
    pd.DataFrame(rows).to_csv(out/'fixed_mask_reproduction.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(seedrows).to_csv(out/'original_per_model_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(maskrows).to_csv(out/'original_mask_composition.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'original_fixed_mask_bootstrap_reproduction.npz',patient_ids=patients,admission_patient_index=inverse,patient_counts=counts,model_seeds=np.array(MODEL_SEEDS),rates=np.array(RATES),metrics=np.array(TARGET_METRICS),per_model_draws=boots,mean_5_model_draws=boots.mean(axis=1))
    receipt=dict(status='PASS',original_masks_exact=True,original_25_rate_logits_exact=True,original_patient_cluster_counts_exact=True,replicates=BOOTSTRAP_REPLICATES,seed=BOOTSTRAP_SEED,one_class_rejected=int(rejected),point_max_error=max_point_err,point_ci_max_error=max_ci_err,sklearn_max_error=max_sklearn_err)
    write_json(R/'results/BASELINE_REPRODUCTION.json',receipt)
    return pd.DataFrame(rows),receipt

def run():
    require(not (R/'results/RESULTS_COMPLETE.json').exists(),'Completed result must not be overwritten')
    lock=verify_lock();guard()
    plan=lock['plan']
    require(plan['mask_seeds']==list(MASK_SEEDS) and plan['model_seeds']==list(MODEL_SEEDS) and plan['rates']==list(RATES),'Locked seeds/rates changed')
    require(plan['metrics']==list(TARGET_METRICS) and plan['original_mask_seed']==BASE_MASK_SEED and plan['bootstrap_replicates']==BOOTSTRAP_REPLICATES and plan['bootstrap_seed']==BOOTSTRAP_SEED,'Locked evaluation rule changed')
    prior_outputs=[R/'results/all_predictions.parquet',R/'statistics/fixed_mask_reproduction.csv',R/'statistics/original_fixed_mask_bootstrap_reproduction.npz',R/'masks/mask_assignments.parquet']+[R/f'masks/mask_seed_{s}.npz' for s in MASK_SEEDS]
    require(not any(p.exists() for p in prior_outputs),'Partial scientific outputs already exist; preserve them and use a reviewed new version')
    checkpoint_bindings={v['model_seed']:v for v in read_json(R/'configs/CHECKPOINT_BINDINGS.json')}
    c=pd.read_parquet(R/'inputs/cohort.parquet');keys=c.sample_id_hash.astype(str).tolist();y=c.hospital_expire_flag.to_numpy(dtype=np.int64)
    require(len(c)==3503 and c.subject_id.nunique()==3295 and c.hadm_id.is_unique and len(set(keys))==3503,'Registered cohort identity changed')
    require(np.isin(y,[0,1]).all() and y.sum()==207,'Cohort labels changed')
    original=load_npz(R/'inputs/original_masks.npz')
    require(np.array_equal(original['sample_id_hash'].astype(str),np.array(keys)),'Original mask row order changed')
    bundles={};matrices={};bindings={}
    for seed in MODEL_SEEDS:
        predpath=R/f'inputs/predictions/{seed}/logits.npz';meta=read_json(R/f'inputs/predictions/{seed}/manifest.json')
        require(meta['method']=='proposed' and meta['seed']==seed and meta['status']=='COMPLETE','Wrong original model binding')
        require(meta['file_sha256']==sha(predpath),'Prediction hash changed')
        require(set(meta['bindings'])==set(COMBINATIONS) and len(set(meta['bindings'].values()))==1,'Seven combinations use different checkpoints')
        bindings[seed]=next(iter(meta['bindings'].values()))
        require(bindings[seed]==checkpoint_bindings[seed]['checkpoint_sha256'],'Registered checkpoint mismatch')
        bundles[seed]=load_npz(predpath)
        matrices[seed]=np.stack([bundles[seed]['combination_'+code] for code in COMBINATIONS])
        require(matrices[seed].shape==(7,3503) and np.isfinite(matrices[seed]).all(),'Invalid original combination predictions')
    event('input_identity_passed',admissions=len(c),patients=3295,model_seeds=list(MODEL_SEEDS),mask_seeds=list(MASK_SEEDS),rates=list(RATES))
    fixed,baseline_receipt=baseline(c,keys,y,original,matrices,bundles)
    # New mask analysis starts only after original Figure4 values and patient CIs reproduce.
    prediction_frames=[];maskframes=[];composition=[];metricrows=[];maskreceipts=[];max_sklearn_err=0.
    canonical=np.asarray(keys)
    for maskseed in MASK_SEEDS:
        payload={'sample_id_hash':canonical};last=None;last_codes=None
        for rate in RATES:
            mask=missing_rate_masks(keys,rate,seed=maskseed)
            require(np.array_equal(mask,missing_rate_masks(keys,rate,seed=maskseed)),'Mask generation not deterministic')
            codes=codes_for(mask);missing=codes!='111';count=int(missing.sum())
            require(count==int(np.floor(len(c)*rate+.5)),'Mask admission fraction mismatch')
            require(mask.dtype==np.bool_ and mask.shape==(3503,3) and mask.any(axis=1).all(),'Illegal mask')
            if last is not None:
                require((missing[last]).all(),'Rate levels no longer nested')
                require(np.array_equal(codes[last],last_codes[last]),'Already-missing cases changed combination across rates')
            last=missing;last_codes=codes
            payload[f'rate_{rate:.1f}']=mask
            digest=mask_digest(keys,mask)
            maskreceipts.append(dict(mask_seed=maskseed,rate=rate,mask_sha256=digest,missing_admissions=count,actual_missing_fraction=count/len(c),shared_model_seeds=5))
            assignment=c[['sample_id_hash','subject_id','hadm_id']].copy()
            assignment['label']=y;assignment['mask_seed']=maskseed;assignment['rate']=rate;assignment['combination']=codes
            for mi,mod in enumerate(['cxr','ecg','labs']):assignment['available_'+mod]=mask[:,mi]
            assignment['any_modality_missing']=missing
            assignment['mask_sha256']=digest
            maskframes.append(assignment)
            for code in COMBINATIONS:
                use=codes==code
                composition.append(dict(mask_seed=maskseed,rate=rate,combination=code,admissions=int(use.sum()),patients=int(c.loc[use,'subject_id'].nunique()),deaths=int(y[use].sum()),proportion=float(use.mean()),proportion_among_missing=float(use.sum()/count) if code!='111' else None,missing_admissions=count,actual_missing_fraction=count/len(c)))
            for modelseed in MODEL_SEEDS:
                logits=mixed_logits(matrices[modelseed],codes)
                values,p,err=score(y,logits);max_sklearn_err=max(max_sklearn_err,err)
                frame=assignment.copy();frame['model_seed']=modelseed;frame['logit']=logits.astype(np.float64);frame['probability']=p;frame['checkpoint_sha256']=bindings[modelseed]
                frame['method']='proposed';frame['cohort']='supplementary_3503';frame['prediction_origin']='original_frozen_seven_combination_logits_gathered_by_new_mask'
                prediction_frames.append(frame)
                metricrows.append(dict(mask_seed=maskseed,model_seed=modelseed,rate=rate,admissions=len(c),patients=c.subject_id.nunique(),deaths=int(y.sum()),missing_admissions=count,actual_missing_fraction=count/len(c),mask_sha256=digest,checkpoint_sha256=bindings[modelseed],**values))
        np.savez_compressed(R/f'masks/mask_seed_{maskseed}.npz',**payload)
        event('new_mask_seed_complete',mask_seed=maskseed,rate_assignments=5,model_tasks=25)
    predictions=pd.concat(prediction_frames,ignore_index=True);assignments=pd.concat(maskframes,ignore_index=True);metrics=pd.DataFrame(metricrows);counts=pd.DataFrame(composition)
    require(len(predictions)==875750 and len(assignments)==175150 and len(metrics)==250 and len(counts)==350,'Incomplete planned execution')
    require(not predictions.duplicated(['mask_seed','model_seed','rate','hadm_id']).any(),'Duplicate prediction task/case')
    require(not assignments.duplicated(['mask_seed','rate','hadm_id']).any(),'Duplicate mask assignment')
    require(predictions.groupby(['mask_seed','rate']).mask_sha256.nunique().eq(1).all(),'Different model seeds did not share identical assignments')
    require(predictions.groupby(['mask_seed','rate','model_seed']).size().eq(3503).all(),'Incomplete mixed cohort task')
    require(predictions.groupby(['sample_id_hash','rate','mask_seed']).combination.nunique().eq(1).all(),'Mask not shared across models')
    require(predictions.groupby('sample_id_hash').label.nunique().eq(1).all(),'Label drift')
    require(predictions.probability.between(0,1).all() and np.isfinite(predictions.probability).all(),'Invalid new probability')
    predictions.to_parquet(R/'results/all_predictions.parquet',index=False)
    assignments.to_parquet(R/'masks/mask_assignments.parquet',index=False)
    counts.to_csv(R/'results/combination_counts.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(maskreceipts).to_csv(R/'results/mask_assignment_index.csv',index=False,encoding='utf-8-sig')
    metrics.to_csv(R/'results/per_model_metrics.csv',index=False,encoding='utf-8-sig')
    meanrows=[]
    for (ms,rate),part in metrics.groupby(['mask_seed','rate'],sort=True):
        require(sorted(part.model_seed.tolist())==list(MODEL_SEEDS),'Five fixed models not complete')
        for m in TARGET_METRICS:
            meanrows.append(dict(mask_seed=int(ms),rate=float(rate),metric=m,mean_5_models=float(part[m].mean()),model_sample_sd=float(part[m].std(ddof=1)),model_min=float(part[m].min()),model_max=float(part[m].max()),models=5,aggregation='arithmetic_mean_of_five_whole_mixed_cohort_metrics'))
    bymask=pd.DataFrame(meanrows);bymask.to_csv(R/'statistics/per_mask_mean_metrics.csv',index=False,encoding='utf-8-sig')
    summaries=[]
    for (rate,m),part in bymask.groupby(['rate','metric'],sort=True):
        require(sorted(part.mask_seed.tolist())==list(MASK_SEEDS),'Ten mask seeds not complete')
        old=row_one(fixed,rate=rate,metric=m);v=part.mean_5_models
        summaries.append(dict(rate=float(rate),metric=m,mask_seeds=10,models_per_mask=5,mask_mean=float(v.mean()),mask_sample_sd=float(v.std(ddof=1)),mask_min=float(v.min()),mask_max=float(v.max()),mask_range=float(v.max()-v.min()),original_fixed_mask_mean=float(old.mean_5_models),original_patient_ci_low=float(old.ci_low),original_patient_ci_high=float(old.ci_high),mean_difference_vs_original=float(v.mean()-old.mean_5_models),max_absolute_difference_vs_original=float(np.abs(v-old.mean_5_models).max()),uncertainty='empirical_variability_across_ten_mask_assignments_not_95pct_CI',equivalence_claim=False))
    pd.DataFrame(summaries).to_csv(R/'statistics/mask_variability_summary.csv',index=False,encoding='utf-8-sig')
    individual=[]
    for (seed,rate),part in metrics.groupby(['model_seed','rate'],sort=True):
        for m in TARGET_METRICS:
            v=part[m]
            individual.append(dict(model_seed=int(seed),rate=float(rate),metric=m,mask_seeds=10,mean=float(v.mean()),mask_sample_sd=float(v.std(ddof=1)),minimum=float(v.min()),maximum=float(v.max()),range=float(v.max()-v.min())))
    pd.DataFrame(individual).to_csv(R/'statistics/per_model_across_masks.csv',index=False,encoding='utf-8-sig')
    comp_summary=[]
    for (rate,code),part in counts.groupby(['rate','combination'],sort=True):
        comp_summary.append(dict(rate=rate,combination=code,mask_seeds=10,admissions_mean=float(part.admissions.mean()),admissions_sd=float(part.admissions.std(ddof=1)),admissions_min=int(part.admissions.min()),admissions_max=int(part.admissions.max()),mean_fraction_of_all_admissions=float(part.proportion.mean())))
    pd.DataFrame(comp_summary).to_csv(R/'statistics/combination_variability_summary.csv',index=False,encoding='utf-8-sig')
    note='''# P1-13 uncertainty definitions\n\nEvery task gathers one frozen logit per admission by its allocated availability mask, converts logits to probabilities in float64, then evaluates all 3,503 admissions together. AUPRC/AUROC are not averages of combination-specific metrics. No averaging of five model probabilities is used.\n\nFor each mask seed and rate, the five model-seed metrics are averaged. The main mask-variability SD is the sample SD (ddof=1) of these TEN means. Min/max are observed bounds among ten seeds, not a confidence interval or a guarantee for future masks. Per-model across-mask summaries and within-mask model SD are reported separately; the 50 outcomes are not pooled into one undifferentiated SD.\n\nOriginal Figure4 CI is reproduced with exactly 2,000 paired subject_id-cluster bootstrap draws (seed20260908), retaining all admissions per selected patient. The original fixed mask stays unchanged in every draw; five model metrics are averaged within a draw. These CIs are conditional on the original mask and fixed five models. No mask-seed resampling enters these CIs. No joint patient-plus-mask 95% CI is claimed.\n\nNew assignments use original NumPy PCG64 and original key-based seed derivation, seeds1001--1010 only. Number of affected admissions is floor(N*rate+0.5); selected admissions are nested across rates for a given seed. The six incomplete combinations have equal sampling probability, not forced equal counts. All five models share the same assignment. The allocation unit is an admission; patient clustering is used for uncertainty, not for assigning the mask.\n\nNo model training, selection, tuning, calibration, checkpoint update or source-mask overwrite. Original seven-combination logits are reused exactly, as the original pressure-evaluation code itself does. This is new mask-allocation/evaluation computation, not new neural-network forward computation or new training. No predeclared practical-equivalence threshold exists; the report describes observed sensitivity without asserting universal stability.\n'''
    (R/'statistics/method.md').write_text(note,encoding='utf-8')
    files={p.relative_to(R).as_posix():sha(p) for folder in ['results','statistics','masks'] for p in sorted((R/folder).rglob('*')) if p.is_file() and p.suffix.lower()!='.log' and p.name not in ['RESULTS_COMPLETE.json','RUN_FAILED.json']}
    complete=dict(status='COMPLETE',time=datetime.datetime.now().astimezone().isoformat(),experiment='P1-13',cohort='supplementary_3503',admissions=3503,patients=3295,deaths=207,model='proposed',model_seeds=list(MODEL_SEEDS),new_mask_seeds=list(MASK_SEEDS),rates=list(RATES),new_mask_assignments=50,new_metric_tasks=250,new_prediction_rows=len(predictions),new_mask_assignment_rows=len(assignments),new_training_runs=0,new_neural_forward_passes=0,frozen_seven_combination_prediction_reuse=True,original_figure4_reproduction=baseline_receipt,metric_unit='whole_mixed_admission_cohort_per_model_then_mean_5_models',mask_sd_unit='ten_mask_seed_means_ddof1',no_model_selection=True,no_parameter_update=True,no_split_label_anchor_update=True,sklearn_crosscheck_max_error=max_sklearn_err,experiment_lock_sha256=sha(R/'configs/EXPERIMENT_LOCK.json'),files=files)
    write_json(R/'results/RESULTS_COMPLETE.json',complete)
    event('COMPLETE',new_metric_tasks=250,new_prediction_rows=len(predictions),new_training_runs=0)

def selftest():
    rng=np.random.default_rng(9181);n=23
    keys=[hashlib.sha256(f'synthetic_only_{i}'.encode()).hexdigest() for i in range(n)]
    y=np.array([0,1,0,1,0,0,0,1,0,0,1,0,0,1,0,0,0,1,0,0,1,0,0])
    maxerr=0.;differ=False
    for seed in [1001,1002]:
        prior=None
        for rate in RATES:
            mask=missing_rate_masks(keys,rate,seed=seed);codes=codes_for(mask)
            require(int((codes!='111').sum())==int(np.floor(n*rate+.5)),'Synthetic admission rounding')
            if prior is not None:
                prior_missing=~prior.all(axis=1)
                require(np.array_equal(mask[prior_missing],prior[prior_missing]),'Synthetic nesting and combination preservation')
            require(np.array_equal(mask,missing_rate_masks(keys,rate,seed=seed)),'Synthetic deterministic mask')
            hashes=[]
            for ms in MODEL_SEEDS:
                mat=rng.normal(size=(7,n));z=mixed_logits(mat,codes)
                expected=np.array([mat[COMBINATIONS.index(code),i] for i,code in enumerate(codes)])
                require(np.array_equal(z,expected),'Synthetic gathering differs')
                vals,p,err=score(y,z);maxerr=max(maxerr,err)
                macro=np.mean([average_precision_score(y,expit(row)) for row in mat])
                differ|=abs(vals['AUPRC']-macro)>1e-4
                hashes.append(mask_digest(keys,mask))
            require(len(set(hashes))==1,'Synthetic models do not share mask')
            prior=mask
    require(differ,'Synthetic test did not distinguish mixed AP from macro AP')
    patients=np.repeat(np.arange(12),2)[:n];pid,inv,cnt,w,reject=patient_cluster_counts(y,patients,replicates=30,seed=BOOTSTRAP_SEED)
    require(np.array_equal(w[:,0],w[:,1]),'Patient admissions not clustered')
    z=np.round(rng.normal(size=n),1);p=expit(z)
    actual=weighted_metrics(y,p,w,logits=z)[:,METRIC_INDEX]
    expected=np.array([[average_precision_score(y,p,sample_weight=ww),roc_auc_score(y,p,sample_weight=ww),brier_score_loss(y,p,sample_weight=ww)] for ww in w])
    require(np.allclose(actual,expected,atol=1e-12,rtol=0),'Weighted bootstrap metrics differ from sklearn')
    receipt=dict(status='PASS_SYNTHETIC_ONLY',no_clinical_data_read=True,no_model_loaded=True,no_training=True,mask_seeds_tested=[1001,1002],five_model_shared_masks=True,mixed_metric_not_macro_verified=True,sklearn_max_error=max(maxerr,float(np.abs(actual-expected).max())),patient_clustering_verified=True)
    write_json(R/'runtime/selftest.json',receipt);event('selftest',**receipt)

if __name__=='__main__':
    parser=argparse.ArgumentParser();choice=parser.add_mutually_exclusive_group(required=True);choice.add_argument('--run',action='store_true');choice.add_argument('--selftest',action='store_true');args=parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            if args.selftest:selftest()
            else:run()
    except Exception as exc:
        if args.run:write_json(R/'results/RUN_FAILED.json',dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),no_training=True))
        raise