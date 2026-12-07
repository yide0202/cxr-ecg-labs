"""U14 Step106 fixed patient-paired statistics; never trains/selects a model.

Shared patient-cluster counts for every task/seed; average five per-seed metrics,
not ensemble predictions. Macro views average combination metrics (no pooling).
AP/ROC group tied scores exactly as sklearn. Holm is the official statsmodels
sorted step-down formula. The p-value is an approximate centered-bootstrap test,
not an uncentered tail count or an exact permutation test.

Official definitions/code inspected:
https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/metrics/_ranking.py
https://github.com/statsmodels/statsmodels/blob/main/statsmodels/stats/multitest.py
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
https://www.stat.cmu.edu/~cshalizi/uADA/24/lectures/ch06.pdf
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(20260904, 20260909))
COMBINATIONS = ('001', '010', '100', '011', '101', '110', '111')
FULL = ('complete_concat', 'weighted_fusion', 'complete_transformer')
SINGLE = ('C2', 'E0', 'Labs')
MISSING_METHODS = ('proposed', 'proposed_no_consistency', 'combination_specific',
                  'medfuse_style', 'drfuse_style', 'zerofill_concat',
                  'zerofill_weighted', 'zerofill_transformer')
METRICS = ('AUROC', 'AUPRC', 'F1', 'Sensitivity', 'Specificity', 'Brier', 'ECE', 'loss')
ALL_METRICS = METRICS + ('RPD_AUPRC', 'RPD_AUROC')
PRIMARY_METRICS = ('AUPRC', 'Brier')
RATE_KEYS = ('0.1', '0.3', '0.5', '0.7', '0.9')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _write_json(path, value, exclusive=True):
    with Path(path).open('x' if exclusive else 'w', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def _ratio(a, b, zero=0.):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)),
                                     zero, dtype=np.float64), where=np.asarray(b) != 0)


def weighted_metrics(labels, probability, weights, *, logits=None, ece_bins=15):
    """Eight metrics for each count/weight row; output float64[B,8].

Both classes need positive weight. Tied scores are grouped before AP/ROC
integration; zero-weight score groups contribute zero. ECE uses 15 risk bins
[k/15,(k+1)/15), final bin closed at 1. Original logits provide exact stable BCE.
"""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probability, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 1:
        w = w[None, :]
    require(y.ndim == 1 and p.shape == y.shape and w.ndim == 2
            and w.shape[1] == len(y) and len(y) > 0, 'Metric shape mismatch')
    require(np.isin(y, [0, 1]).all() and np.isfinite(p).all()
            and ((p >= 0) & (p <= 1)).all(), 'Invalid label/probability')
    require(np.isfinite(w).all() and (w >= 0).all(), 'Invalid bootstrap weights')
    require(ece_bins == 15, 'The prespecified ECE uses exactly 15 risk bins')
    total = w.sum(axis=1)
    positive = w @ y
    negative = total - positive
    require((positive > 0).all() and (negative > 0).all(), 'Single-class metric draw')
    order = np.argsort(-p, kind='stable')
    score = p[order]
    last = np.r_[np.flatnonzero(np.diff(score)), len(y) - 1]
    sorted_w = w[:, order]
    tp_curve = np.cumsum(sorted_w * y[order], axis=1)[:, last]
    fp_curve = np.cumsum(sorted_w * (1 - y[order]), axis=1)[:, last]
    group_positive = np.diff(tp_curve, axis=1, prepend=0.)
    group_negative = np.diff(fp_curve, axis=1, prepend=0.)
    ap = np.sum(_ratio(tp_curve, tp_curve + fp_curve) * group_positive, axis=1) / positive
    auc = np.sum(group_negative * (tp_curve - group_positive / 2), axis=1) / (positive * negative)
    pred = p >= .5
    tp = w @ (y * pred)
    fp = w @ ((1 - y) * pred)
    fn = positive - tp
    tn = negative - fp
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    sensitivity = tp / positive
    specificity = tn / negative
    brier = (w @ ((p - y) ** 2)) / total
    bin_index = np.minimum((p * ece_bins).astype(np.int64), ece_bins - 1)
    residual = (p - y)[:, None] * (bin_index[:, None] == np.arange(ece_bins))
    ece = np.abs(w @ residual).sum(axis=1) / total
    if logits is None:
        require(((p > 0) & (p < 1)).all(), 'Endpoint probabilities require original logits')
        z = np.log(p) - np.log1p(-p)
    else:
        z = np.asarray(logits, dtype=np.float64)
        require(z.shape == y.shape and np.isfinite(z).all(), 'Invalid logits')
        require(np.allclose(expit(z), p, rtol=0, atol=2e-14), 'Logit/probability mismatch')
    loss = (w @ (np.logaddexp(0, z) - y * z)) / total
    answer = np.column_stack((auc, ap, f1, sensitivity, specificity, brier, ece, loss))
    require(np.isfinite(answer).all(), 'Nonfinite metric')
    require((answer[:, :7] >= -2e-14).all() and (answer[:, :7] <= 1 + 2e-14).all(),
            'Metric range invalid')
    return answer


def patient_cluster_counts(labels, patient_ids, replicates=2000, seed=20260908):
    """Unstratified patient draws retaining all admissions in each cluster.

Single-class draws are rejected jointly for all models; rejection count and
the accepted shared matrix are preserved. No sampling seeds are selected.
"""
    y = np.asarray(labels, dtype=np.int64)
    patient_ids = np.asarray(patient_ids)
    require(y.shape == patient_ids.shape and y.ndim == 1, 'Cluster identity shape mismatch')
    require(np.isin(y, [0, 1]).all() and np.unique(y).size == 2, 'Cluster labels invalid')
    patients, inverse = np.unique(patient_ids, return_inverse=True)
    require(len(patients) > 1 and replicates >= 2, 'Insufficient clusters/replicates')
    rng = np.random.default_rng(seed)
    rows = np.empty((replicates, len(patients)), dtype=np.int32)
    rejected = 0
    accepted = 0
    cluster_positive = np.bincount(inverse, weights=y, minlength=len(patients))
    cluster_negative = np.bincount(inverse, weights=1-y, minlength=len(patients))
    while accepted < replicates:
        selected = rng.integers(0, len(patients), size=len(patients))
        count = np.bincount(selected, minlength=len(patients))
        if count @ cluster_positive <= 0 or count @ cluster_negative <= 0:
            rejected += 1
            require(rejected <= replicates*10, 'Excessive single-class bootstrap draws')
            continue
        rows[accepted] = count
        accepted += 1
    return patients, inverse, rows, rows[:, inverse], rejected


def centered_bootstrap_pvalue(point_difference, bootstrap_differences):
    """Approximate nonstudentized two-sided H0: population difference is zero.

Null proxy = delta_star - delta_hat, NOT delta_star. Monte Carlo correction
is (extreme+1)/(B+1). CIs remain prespecified percentile intervals.
"""
    draws = np.asarray(bootstrap_differences, dtype=np.float64)
    require(draws.ndim == 1 and len(draws) >= 2 and np.isfinite(draws).all()
            and np.isfinite(point_difference), 'Invalid bootstrap test data')
    centered = draws - float(point_difference)
    tolerance = 100*np.finfo(np.float64).eps*max(1., abs(float(point_difference)))
    extreme = np.count_nonzero(np.abs(centered) >= abs(float(point_difference))-tolerance)
    return float((extreme+1)/(len(draws)+1))


def holm_adjust(pvalues):
    """Statsmodels' sorted step-down Bonferroni formula, no new dependency."""
    p = np.asarray(pvalues, dtype=np.float64)
    require(p.ndim == 1 and len(p)>0 and np.isfinite(p).all()
            and ((p>=0)&(p<=1)).all(), 'Invalid Holm family')
    order = np.argsort(p, kind='stable')
    adjusted_sorted = np.minimum(1., np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    result = np.empty_like(p)
    result[order] = adjusted_sorted
    return result


def add_rpd(point, draws, reference_point, reference_draws):
    """Append same-seed RPD for AP/AUROC; never clip negative values."""
    indices = [METRICS.index('AUPRC'), METRICS.index('AUROC')]
    reference_p = reference_point[:, indices]
    reference_b = reference_draws[:, :, indices]
    require((reference_p>0).all() and (reference_b>0).all(), 'Zero full-reference RPD denominator')
    p = (reference_p-point[:,indices])/reference_p
    b = (reference_b-draws[:,:,indices])/reference_b
    return np.concatenate((point,p),axis=-1), np.concatenate((draws,b),axis=-1)


def _combination(value):
    if pd.isna(value) or str(value) in ('','nan','None'):
        return ''
    text = str(value)
    if text.endswith('.0'):
        text = text[:-2]
    require(text in COMBINATIONS or text.zfill(3) in COMBINATIONS, 'Invalid requested combination')
    return text.zfill(3)


def _rate(value):
    if pd.isna(value) or str(value) in ('','nan','None'):
        return ''
    text = format(float(value), '.1f')
    require(text in RATE_KEYS, 'Unexpected missing rate')
    return text


def expected_keys():
    keys = [(m,'source',c,'') for m,c in zip(SINGLE,('100','010','001'))]
    keys += [(m,'complete','111','') for m in FULL]
    for m in MISSING_METHODS:
        keys += [(m,'7comb',c,'') for c in COMBINATIONS]
        keys += [(m,'missing_rate','',r) for r in RATE_KEYS]
    require(len(keys)==102 and len(set(keys))==102, 'Prespecified task key defect')
    return keys


def comparison_keys():
    """107 fixed contrasts; AP+Brier forms one family of 214 tests."""
    answer=[]
    sources={m:(m,'source',c,'') for m,c in zip(SINGLE,('100','010','001'))}
    for full in FULL:
        for single in SINGLE:
            answer.append(((full,'complete','111',''),sources[single],'full_vs_single'))
    for comparator in MISSING_METHODS:
        if comparator=='proposed':
            continue
        views=([('7comb',c,'') for c in COMBINATIONS]+[('missing_rate','',r) for r in RATE_KEYS]
               +[('macro7','',''),('missing6','','')])
        for suite,combo,rate in views:
            answer.append((('proposed',suite,combo,rate),(comparator,suite,combo,rate),
                           'proposed_vs_missing_baseline'))
    require(len(answer)==107, 'Prespecified comparison count defect')
    return answer


def _record(key,protocol=''):
    return dict(model=key[0],suite=key[1],requested_combination=key[2],
                missing_rate=key[3],protocol=protocol)


def _metric_input_index(frame):
    require({'task_id','seed','metric','value'}.issubset(frame.columns),
            'all_metrics_long.csv requires task_id,seed,metric,value')
    require(not frame.duplicated(['task_id','seed','metric']).any(), 'Duplicate input metric')
    return {(str(r.task_id),int(r.seed),str(r.metric)):float(r.value)
            for r in frame.itertuples(index=False)}


def compute(frame,metrics_frame,settings,*,progress=None):
    """Input-only computation from accepted standardized tables; no file IO."""
    require(settings['bootstrap_replicates'] in (2000,9999) and settings['bootstrap_seed']==20260908,
            'Bootstrap plan differs from prespecified values')
    require(settings['confidence_level']==.95 and settings['pvalue_method']=='centered_bootstrap',
            'Inference plan changed')
    require(settings['expected_primary_comparisons']==214 and settings['holm_alpha']==.05,
            'Holm family differs from prespecified plan')
    needed={'model','suite','requested_combination','missing_rate','protocol','seed','task_id',
            'sample_id_hash','subject_id','hadm_id','label','probability','logit','mask'}
    require(needed.issubset(frame.columns), 'Prediction schema missing: '+str(needed-set(frame.columns)))
    require('split' not in frame or frame['split'].eq('test').all(), 'Statistics require fixed internal test')
    data=frame.copy()
    data['_combination']=data.requested_combination.map(_combination)
    data['_rate']=data.missing_rate.map(_rate)
    keys=expected_keys()
    grouped={tuple(k):g for k,g in data.groupby(['model','suite','_combination','_rate'],sort=False,dropna=False)}
    require(set(grouped)==set(keys), 'Unexpected/missing statistics task groups')
    reference_key=('weighted_fusion','complete','111','')
    reference_group=grouped[reference_key]
    identity=reference_group[reference_group.seed==SEEDS[0]].sort_values('sample_id_hash')
    require(identity.sample_id_hash.is_unique and len(identity)>0, 'Reference identity duplicated/empty')
    ids=np.asarray(identity.sample_id_hash.astype(str).tolist(),dtype=str)
    y=identity.label.to_numpy(dtype=np.int64)
    patient_ids=identity.subject_id.to_numpy()
    admissions=identity.hadm_id.to_numpy()
    patients,inverse,counts,weights,rejected=patient_cluster_counts(
        y,patient_ids,settings['bootstrap_replicates'],settings['bootstrap_seed'])
    all_weights=np.vstack((np.ones((1,len(y))),weights)).astype(np.float64)
    metric_input=_metric_input_index(metrics_frame)
    points,distributions,protocols,masks={},{},{},{}
    maximum_metric_error=0.
    for number,key in enumerate(keys,1):
        group=grouped[key]
        require(set(group.seed.astype(int))==set(SEEDS), 'Seed coverage changed: '+str(key))
        require(group.protocol.nunique()==1, 'Protocol differs within a task')
        protocols[key]=str(group.protocol.iloc[0])
        one_seed=[]
        one_bootstrap=[]
        for seed in SEEDS:
            selected=group[group.seed==seed]
            require(selected.sample_id_hash.is_unique and set(selected.sample_id_hash)==set(ids),
                    'Paired sample identity mismatch: '+str((key,seed)))
            selected=selected.set_index('sample_id_hash').loc[ids]
            require(np.array_equal(selected.label.to_numpy(),y)
                    and np.array_equal(selected.subject_id.to_numpy(),patient_ids)
                    and np.array_equal(selected.hadm_id.to_numpy(),admissions), 'Label/patient/admission mismatch')
            require(selected.task_id.nunique()==1, 'One task per seed required')
            task_id=str(selected.task_id.iloc[0])
            mask=np.asarray([str(x) for x in selected['mask']])
            if key in masks:
                require(np.array_equal(masks[key],mask), 'Mask differs across seeds')
            else:
                masks[key]=mask
            values=weighted_metrics(y,selected.probability.to_numpy(dtype=np.float64),all_weights,
                                    logits=selected.logit.to_numpy(dtype=np.float64))
            for j,metric in enumerate(METRICS):
                lookup=(task_id,seed,metric)
                require(lookup in metric_input, 'Step105 metric missing: '+str(lookup))
                error=abs(float(values[0,j])-metric_input[lookup])
                maximum_metric_error=max(maximum_metric_error,error)
                require(error<=2e-12, 'Metric differs from Step105: '+str((lookup,error)))
            one_seed.append(values[0])
            one_bootstrap.append(values[1:])
        points[key]=np.stack(one_seed,axis=0)
        distributions[key]=np.stack(one_bootstrap,axis=1)
        if progress:
            progress(number,len(keys),key)
    for suite,combo,rate in ([('7comb',c,'') for c in COMBINATIONS]
                           +[('missing_rate','',r) for r in RATE_KEYS]):
        base=masks[('proposed',suite,combo,rate)]
        require(all(np.array_equal(base,masks[(m,suite,combo,rate)]) for m in MISSING_METHODS),
                'Masks differ across comparator methods')
    ref_point,ref_draws=points[reference_key],distributions[reference_key]
    for key in keys:
        points[key],distributions[key]=add_rpd(points[key],distributions[key],ref_point,ref_draws)
    for model in MISSING_METHODS:
        for view,combinations in [('macro7',COMBINATIONS),('missing6',COMBINATIONS[:-1])]:
            key=(model,view,'','')
            constituents=[(model,'7comb',c,'') for c in combinations]
            points[key]=np.mean([points[k] for k in constituents],axis=0)
            distributions[key]=np.mean([distributions[k] for k in constituents],axis=0)
            protocols[key]=protocols[constituents[0]]
            keys.append(key)
    require(len(keys)==118, 'Macro view count differs')
    summary_rows=[]
    means={k:points[k].mean(axis=0) for k in keys}
    mean_draws={k:distributions[k].mean(axis=1) for k in keys}
    for key in keys:
        require(np.isfinite(distributions[key]).all(), 'Nonfinite bootstrap distribution')
        low,high=np.quantile(mean_draws[key],[.025,.975],axis=0)
        for j,metric in enumerate(ALL_METRICS):
            summary_rows.append(dict(**_record(key,protocols[key]),metric=metric,
                mean=float(means[key][j]),sample_sd=float(points[key][:,j].std(ddof=1)),
                ci95_low=float(low[j]),ci95_high=float(high[j]),seeds=5,
                patient_clusters=len(patients),admissions=len(y),bootstrap_replicates=settings['bootstrap_replicates'],
                bootstrap_seed=20260908,
                confidence_scope='patient-cluster percentile CI conditional on five fixed fits',
                aggregation='mean_of_per_seed_metrics_not_probability_ensemble',
                view_aggregation='mean_of_combination_metrics' if key[1] in ('macro7','missing6') else 'single_task',
                calibrated=False))
    paired_rows=[]
    family_indices=[]
    for left,right,family_part in comparison_keys():
        delta=means[left]-means[right]
        paired_draws=mean_draws[left]-mean_draws[right]
        low,high=np.quantile(paired_draws,[.025,.975],axis=0)
        for j,metric in enumerate(ALL_METRICS):
            if metric=='AUPRC':
                require(means[right][j]>0 and (mean_draws[right][:,j]>0).all(), 'AP effect denominator invalid')
                effect=delta[j]/means[right][j]
                effect_draws=paired_draws[:,j]/mean_draws[right][:,j]
                effect_definition='relative_AUPRC_gain_(left_minus_right)/right'
            else:
                effect=delta[j]
                effect_draws=paired_draws[:,j]
                effect_definition='absolute_metric_difference_left_minus_right'
            effect_low,effect_high=np.quantile(effect_draws,[.025,.975])
            primary=metric in PRIMARY_METRICS
            row=dict(left_model=left[0],right_model=right[0],suite=left[1],
                requested_combination=left[2],missing_rate=left[3],right_suite=right[1],
                right_combination=right[2],contrast_family_part=family_part,metric=metric,
                left_mean=float(means[left][j]),right_mean=float(means[right][j]),
                difference_left_minus_right=float(delta[j]),ci95_low=float(low[j]),ci95_high=float(high[j]),
                effect_size=float(effect),effect_size_definition=effect_definition,
                effect_ci95_low=float(effect_low),effect_ci95_high=float(effect_high),
                higher_is_better=metric not in ('Brier','ECE','loss','RPD_AUPRC','RPD_AUROC'),
                primary_comparison=primary,
                pvalue_raw=centered_bootstrap_pvalue(delta[j],paired_draws[:,j]) if primary else None,
                pvalue_holm=None,holm_reject=None,holm_family_size=214 if primary else None,
                pvalue_method='approximate_nonstudentized_centered_patient_bootstrap_two_sided' if primary else 'not_tested_CI_only',
                paired_seeds=5,patient_clusters=len(patients),admissions=len(y),
                bootstrap_replicates=settings['bootstrap_replicates'],bootstrap_seed=20260908,calibrated=False)
            if primary:
                family_indices.append(len(paired_rows))
            paired_rows.append(row)
    require(len(family_indices)==214, 'Primary hypothesis family must contain all 214 tests')
    adjusted=holm_adjust([paired_rows[i]['pvalue_raw'] for i in family_indices])
    for index,value in zip(family_indices,adjusted):
        paired_rows[index]['pvalue_holm']=float(value)
        paired_rows[index]['holm_reject']=bool(value<=settings['holm_alpha'])
    arrays={'metric_names':np.asarray(ALL_METRICS),'seeds':np.asarray(SEEDS),
            'group_keys_json':np.asarray([json.dumps(k) for k in keys]),
            'point_per_seed':np.stack([points[k] for k in keys]),
            'bootstrap_per_seed':np.stack([distributions[k] for k in keys]),
            'bootstrap_mean_over_seeds':np.stack([mean_draws[k] for k in keys])}
    draw_arrays={'patients':patients,'sample_id_hash':ids,'patient_inverse':inverse,
                 'patient_cluster_counts':counts,'admission_counts':weights,
                 'rejected_single_class_draws':np.asarray(rejected)}
    details=dict(groups=102,groups_with_macro_views=118,metric_ci_rows=len(summary_rows),
        paired_contrasts=107,paired_metric_rows=len(paired_rows),primary_hypotheses=214,
        rejected_single_class_draws=rejected,patient_clusters=len(patients),admissions=len(y),
        seeds=list(SEEDS),maximum_absolute_difference_from_step105=maximum_metric_error,
        RPD_definition='(weighted_fusion_complete111_same_seed_metric-current_metric)/reference_metric; AP and AUROC only; negative retained',
        bootstrap_scope='One shared patient-count matrix across every model/seed/combination/rate; all admissions clustered by subject_id',
        pvalue_scope='Approximate centered nonstudentized bootstrap test, not exact permutation; (extreme+1)/(B+1)',
        holm_scope='Single prespecified family of 214 AP/Brier tests; never split by observed results',
        minimum_raw_pvalue=1/(settings['bootstrap_replicates']+1),
        minimum_holm_adjusted_pvalue=214/(settings['bootstrap_replicates']+1),
        ci_scope='Patient-cluster percentile CI conditional on five fixed fits and historically exposed internal test; no seed resampling/external confirmation',
        ensemble=False,temperature_scaling=False,training=False,model_selection=False)
    return pd.DataFrame(summary_rows),pd.DataFrame(paired_rows),arrays,draw_arrays,details


def run(plan_path=None,predictions_path=None,metrics_path=None,output_dir=None):
    """Real-data execution is gated by Step104/105 PASS acceptance records."""
    plan_path=Path(plan_path or ROOT/'05_configs/u14_plan.json')
    predictions_path=Path(predictions_path or ROOT/'07_analysis/all_predictions.parquet')
    metrics_path=Path(metrics_path or ROOT/'07_analysis/all_metrics_long.csv')
    output_dir=Path(output_dir or ROOT/'07_analysis/statistics')
    require(output_dir.resolve()==(ROOT/'07_analysis/statistics').resolve(), 'Unexpected output directory')
    for path in (plan_path,predictions_path,metrics_path):
        require(path.resolve().is_relative_to(ROOT.resolve()) and path.is_file(), 'Input outside formal branch/missing')
    acceptances=[ROOT/f'01_inventory/u14/step{step}_acceptance.json' for step in (104,105)]
    for path in acceptances:
        require(_read(path).get('status')=='PASS', 'Step104/105 must pass before real statistics')
    plan=_read(plan_path)
    amendment_path=ROOT/'05_configs/u14_statistics_resolution_amendment.json'
    amendment=_read(amendment_path)
    require(amendment['base_plan_sha256']==file_sha(plan_path), 'Amendment base-plan SHA mismatch')
    require(amendment['base_plan']==str(plan_path.relative_to(ROOT)).replace('\\','/'),
            'Amendment references another plan')
    require(amendment['changed_field']=='statistics.bootstrap_replicates'
            and amendment['old_value']==2000 and amendment['new_value']==9999
            and amendment['all_other_settings_unchanged'] is True,
            'Unsupported statistical budget amendment')
    require(plan['statistics']['bootstrap_replicates']==amendment['old_value'],
            'Original statistical budget changed')
    settings=dict(plan['statistics'])
    settings['bootstrap_replicates']=amendment['new_value']
    lock=ROOT/'FINAL_MAINLINE_RETRAIN_V2_LOCK.json'
    sidecar=ROOT/'FINAL_MAINLINE_RETRAIN_V2_LOCK.sha256'
    require(lock.is_file() and sidecar.is_file(), 'Formal lock missing')
    expected_lock_sha=sidecar.read_text(encoding='utf-8-sig').strip().split()[0]
    require(file_sha(lock)==expected_lock_sha, 'Formal lock SHA mismatch')
    require(expected_lock_sha==plan['formal_final_lock_sha256'], 'Formal lock differs from U14 plan')
    require(tuple(plan['seeds'])==SEEDS, 'U14 seed identity differs')
    output_dir.mkdir(parents=True,exist_ok=True)
    names=('metric_ci.csv','paired_comparisons.csv','bootstrap_distributions.npz',
           'bootstrap_patient_weights.npz','statistics_manifest.json')
    require(not any((output_dir/name).exists() for name in names),
            'Existing statistics retained; refusing overwrite/unreviewed rerun')
    manifest_path=output_dir/'statistics_manifest.json'
    evidence_paths=[plan_path,amendment_path,predictions_path,metrics_path,lock,sidecar,Path(__file__),
                    Path(__file__).with_name('test_statistics.py')]+acceptances
    evidence={str(p.relative_to(ROOT)):file_sha(p) for p in evidence_paths}
    started=datetime.now(timezone.utc).isoformat()
    _write_json(manifest_path,dict(status='RUNNING',started_at=started,input_sha256=evidence))
    try:
        frame=pd.read_parquet(predictions_path)
        metrics_frame=pd.read_csv(metrics_path,dtype={'task_id':str,'metric':str})
        result=compute(frame,metrics_frame,settings,
                       progress=lambda done,total,key:print('U14_STATISTICS',done,total,key,flush=True))
        summary,comparisons,distributions,patient_weights,details=result
        summary.to_csv(output_dir/'metric_ci.csv',index=False,encoding='utf-8')
        comparisons.to_csv(output_dir/'paired_comparisons.csv',index=False,encoding='utf-8')
        np.savez_compressed(output_dir/'bootstrap_distributions.npz',**distributions)
        np.savez_compressed(output_dir/'bootstrap_patient_weights.npz',**patient_weights)
        require(all(file_sha(ROOT/rel)==h for rel,h in evidence.items()), 'Input changed during statistics')
        artifacts={name:file_sha(output_dir/name) for name in names[:-1]}
        record=dict(status='COMPLETE',step=106,component='uncalibrated_patient_statistics',
            started_at=started,completed_at=datetime.now(timezone.utc).isoformat(),
            final_lock_sha256=expected_lock_sha,input_sha256=evidence,artifact_sha256=artifacts,
            settings=settings,budget_amendment=amendment,
            analysis_plan_timing=plan['analysis_plan_timing'],**details)
        _write_json(manifest_path,record,exclusive=False)
        return record
    except Exception as exc:
        _write_json(manifest_path,dict(status='FAILED_STOP',started_at=started,input_sha256=evidence,
            error=repr(exc),traceback=traceback.format_exc()),exclusive=False)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--predictions',type=Path)
    parser.add_argument('--metrics',type=Path)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.plan,args.predictions,args.metrics,args.output_dir),ensure_ascii=False))
