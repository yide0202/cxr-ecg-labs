"""Fixed Step81 patient-paired bootstrap and descriptive five-seed summaries.

No model selection, threshold optimization, calibration, or fitting occurs here.
Only newly generated, final-lock-bound predictions may enter these statistics.
"""
from runtime import *
import argparse,traceback
import numpy as np
import pandas as pd
from evaluator import metrics

METRICS=('AUPRC','AUROC','F1','Sensitivity','Specificity','Brier')
FULL=('complete_concat','weighted_fusion','complete_transformer')
SINGLE=('C2','E0','Labs')


def vector(labels,logits):
    m=metrics(labels,logits)
    result=np.asarray([m[k] for k in METRICS],dtype=np.float64)
    check(np.isfinite(result).all(),'Nonfinite paired metric vector')
    return result


def patient_bootstrap(labels,patient_ids,logits,plan,progress=None):
    """Same Step81 resampling unit/statistic; all named comparators prespecified."""
    patients=np.unique(patient_ids)
    clusters=[np.flatnonzero(patient_ids==subject) for subject in patients]
    check(len(patients)>1 and len(np.unique(labels))==2,'Paired evaluation needs patients and two outcome classes')
    names=FULL+SINGLE
    check(set(logits)==set(names),'Unexpected comparison family')
    check(all(np.asarray(logits[f]).shape==(5,len(labels)) for f in names),'Five-seed prediction shape mismatch')
    point={f:np.mean([vector(labels,z) for z in logits[f]],axis=0) for f in names}
    raw={f:np.asarray([vector(labels,z) for z in logits[f]]) for f in names}
    n=plan['replicates'];rng=np.random.default_rng(plan['seed'])
    draws={f:np.empty((n,len(METRICS)),dtype=np.float64) for f in names}
    discarded=0;done=0
    while done<n:
        selected=rng.integers(0,len(patients),size=len(patients))
        rows=np.concatenate([clusters[i] for i in selected]);y=labels[rows]
        if len(np.unique(y))<2:
            discarded+=1;check(discarded<=n,'Too many single-class patient-cluster draws');continue
        for f in names:
            draws[f][done]=np.mean([vector(y,z[rows]) for z in logits[f]],axis=0)
        done+=1
        if progress and done%200==0:progress(done,n)
    comparisons=[]
    for f in FULL:
        for s in SINGLE:
            delta=point[f]-point[s];samples=draws[f]-draws[s]
            relative=(draws[f][:,0]-draws[s][:,0])/draws[s][:,0]
            for j,metric in enumerate(METRICS):
                low,high=np.quantile(samples[:,j],[.025,.975])
                effect=delta[j]/point[s][j] if metric=='AUPRC' else delta[j]
                elo,ehi=np.quantile(relative,[.025,.975]) if metric=='AUPRC' else (low,high)
                comparisons.append(dict(complete_model=f,single_modality=s,metric=metric,
                    full_mean=float(point[f][j]),unimodal_mean=float(point[s][j]),
                    difference_full_minus_unimodal=float(delta[j]),ci95_low=float(low),ci95_high=float(high),
                    effect_size=float(effect),effect_size_definition='relative_AUPRC_gain' if metric=='AUPRC' else 'absolute_metric_difference',
                    effect_ci95_low=float(elo),effect_ci95_high=float(ehi),higher_is_better=metric!='Brier',
                    patient_clusters=len(patients),admissions=len(labels),paired_seeds=5,
                    bootstrap_replicates=n,bootstrap_seed=plan['seed'],cohort_sha256=COHORT_SHA,test_selection=False))
    summary={f:{metric:dict(mean=float(point[f][j]),sample_sd=float(raw[f][:,j].std(ddof=1)),
        patient_bootstrap_ci95=list(map(float,np.quantile(draws[f][:,j],[.025,.975]))))
        for j,metric in enumerate(METRICS)} for f in names}
    return comparisons,summary,draws,discarded


def run(expected_sha):
    from final_lock import require_final_lock
    from final_test_evaluation import load_evaluation_index
    lock=require_final_lock(expected_sha)
    evaluation=load_evaluation_index(expected_sha)
    bundles=evaluation['bundles'] if isinstance(evaluation,dict) else evaluation
    plan=lock['evaluation_plan'];status_path=output('07_analysis/final_statistics_status.json')
    if status_path.exists():
        previous=read(status_path)
        check(previous['status']=='COMPLETE' and previous['final_lock_sha256']==expected_sha,
              'Incomplete/failed statistics retained; no silent overwrite')
        for rel,h in previous['artifacts'].items():check(sha(output(rel))==h,'Frozen statistic changed')
        return previous
    json_write(status_path,dict(status='RUNNING',final_lock_sha256=expected_sha),exclusive=True)
    try:
        cohort=pd.read_parquet(output('03_processed/test/cohort.parquet'))
        check(cohort['split'].eq('test').all() and cohort.sample_id_hash.is_unique,'Statistics test identity invalid')
        ids=cohort.sample_id_hash.tolist();y=cohort.hospital_expire_flag.to_numpy();subjects=cohort.subject_id.to_numpy()
        logits={f:[] for f in FULL+SINGLE};evidence={};raw_rows=[];all_rows=[]
        for bundle in bundles:
            method=bundle['method'];seed=bundle['seed']
            path=output(bundle['predictions']);evidence[bundle['predictions']]=sha(path)
            frame=pd.read_parquet(path)
            check(frame['split'].eq('test').all() and frame.seed.eq(seed).all(),'Statistics bundle split/seed mismatch')
            for task_id,group in frame.groupby('task_id',sort=False):
                check(group.sample_id_hash.is_unique and set(group.sample_id_hash)==set(ids),'Statistics task patient coverage differs')
                group=group.set_index('sample_id_hash').loc[ids]
                check(np.array_equal(group.label.to_numpy(),y),'Statistics task label mismatch')
                m=metrics(y,group.logit.to_numpy())
                all_rows.append(dict(method=method,seed=seed,task_id=task_id,protocol=str(group.protocol.iloc[0]),
                    suite=str(group.suite.iloc[0]),requested_combination=group.requested_combination.iloc[0],
                    missing_rate=group.missing_rate.iloc[0],
                    combination=str(group.combination.iloc[0]) if group.combination.nunique()==1 else 'mixed_rate',**m))
            if method not in logits:continue
            check(len(frame)==len(ids),'Step81 source must have one complete/native-combination row per patient')
            frame=frame.set_index('sample_id_hash').loc[ids]
            check(np.array_equal(frame.label.to_numpy(),y),'Step81 paired labels differ')
            check(np.array_equal(frame.subject_id.to_numpy(),subjects),'Step81 patient clusters differ')
            z=frame.logit.to_numpy(dtype=np.float64)
            logits[method].append((seed,z))
            raw_rows.append(dict(family=method,seed=seed,**metrics(y,z)))
        for f in logits:
            check(sorted(s for s,z in logits[f])==SEEDS,'Step81 five-seed coverage differs: '+f)
            logits[f]=np.stack([z for s,z in sorted(logits[f],key=lambda x:x[0])])
        comparisons,summary,draws,discarded=patient_bootstrap(y,subjects,logits,plan['bootstrap'],
            progress=lambda done,total:print('PAIRED_PATIENT_BOOTSTRAP',done,total,flush=True))
        out={}
        def csv(rel,frame):
            check(not output(rel).exists(),'Refusing statistic output overwrite: '+rel)
            frame.to_csv(output(rel),index=False);out[rel]=sha(output(rel))
        csv('07_analysis/complete_gain_bootstrap.csv',pd.DataFrame(comparisons))
        csv('07_analysis/complete_test_metrics.csv',pd.DataFrame(raw_rows))
        dist='07_analysis/complete_bootstrap_distributions.npz'
        check(not output(dist).exists(),'Existing bootstrap distribution')
        np.savez(output(dist),**draws);out[dist]=sha(output(dist))
        raw_frame=pd.DataFrame(all_rows)
        check(len(raw_frame)==510,'Unified statistics expected 510 prespecified task slices')
        csv('07_analysis/unified_test_metrics.csv',raw_frame)
        aggregate=[]
        keys=['method','suite','requested_combination','missing_rate']
        for key,items in raw_frame.groupby(keys,dropna=False,sort=True):
            check(sorted(items.seed.tolist())==SEEDS,'Summary must contain exactly the five fixed seeds')
            check(items.protocol.nunique()==1 and items.combination.nunique()==1,'Task summary differs between seeds')
            record=dict(zip(keys,key));record.update(protocol=items.protocol.iloc[0],combination=items.combination.iloc[0],seeds=5)
            for metric in ('AUPRC','Brier','AUROC','F1','Sensitivity','Specificity','loss'):
                record[metric+'_mean']=float(items[metric].mean());record[metric+'_sample_sd']=float(items[metric].std(ddof=1))
            aggregate.append(record)
        csv('07_analysis/unified_test_summary.csv',pd.DataFrame(aggregate))
        views=[]
        for (method,seed),group in raw_frame[raw_frame.suite.eq('7comb')].groupby(['method','seed']):
            check(set(group.combination)==set(COMBINATIONS) and len(group)==7,'Missing-input view coverage differs')
            for view,selected in [('complete111',group[group.combination.eq('111')]),
                                  ('missing6',group[~group.combination.eq('111')]),('macro7',group)]:
                views.append(dict(method=method,seed=int(seed),view=view,
                    AUPRC=float(selected.AUPRC.mean()),Brier=float(selected.Brier.mean())))
        view_frame=pd.DataFrame(views);csv('07_analysis/missing_view_metrics.csv',view_frame)
        view_summary=[]
        for (method,view),group in view_frame.groupby(['method','view']):
            check(sorted(group.seed.tolist())==SEEDS,'Missing view seed coverage differs')
            view_summary.append(dict(method=method,view=view,seeds=5,
                AUPRC_mean=float(group.AUPRC.mean()),AUPRC_sample_sd=float(group.AUPRC.std(ddof=1)),
                Brier_mean=float(group.Brier.mean()),Brier_sample_sd=float(group.Brier.std(ddof=1))))
        csv('07_analysis/missing_view_summary.csv',pd.DataFrame(view_summary))
        stats=dict(status='COMPLETE',final_lock_sha256=expected_sha,summary=summary,
            paired_comparisons=comparisons,bootstrap={**plan['bootstrap'],'discarded_single_class_draws':discarded},
            admissions=len(y),patient_clusters=len(np.unique(subjects)),prevalence=float(y.mean()),
            test_designation='historically exposed internal test',primary_full_reference='weighted_fusion',
            reference_reselected=False,test_used_for_model_selection=False,evidence_sha256=evidence,
            confidence_scope='Patient-cluster percentile intervals conditional on these five fixed fits and this historically exposed internal split; not an external confirmation or an ensemble.')
        json_write('07_analysis/complete_statistics.json',stats,exclusive=True)
        out['07_analysis/complete_statistics.json']=sha(ROOT/'07_analysis/complete_statistics.json')
        json_write('01_inventory/step81_acceptance.json',dict(status='PASS',step=81,paired_same_patients=True,
            comparisons=54,metric_count=6,full_models=3,prespecified_single_modalities=3,
            gain_required_for_pass=False,negative_results_retained=True,final_lock_sha256=expected_sha),exclusive=True)
        out['01_inventory/step81_acceptance.json']=sha(ROOT/'01_inventory/step81_acceptance.json')
        require_final_lock(expected_sha)
        complete=dict(status='COMPLETE',final_lock_sha256=expected_sha,artifacts=out,
            model_selection=False,new_training_runs=0)
        json_write(status_path,complete);return complete
    except Exception as exc:
        json_write(status_path,dict(status='FAILED_STOP',final_lock_sha256=expected_sha,error=repr(exc),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--final-lock-sha',required=True);a=p.parse_args()
    registry=read(ROOT/'01_inventory/input_registry.json');install_guard(registry['allowed_main_reads'])
    run(a.final_lock_sha)
