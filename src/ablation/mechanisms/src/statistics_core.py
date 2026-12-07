"""Fixed P1-08 paired patient-cluster statistics; no model loading or training.

Run --selftest on synthetic inputs only. A normal run is authorized only after
all 25 conditions have been frozen and evaluation has completed in this root.
"""
from __future__ import annotations
from pathlib import Path
import os, sys, json, hashlib, argparse, time
ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
for name in ('TEMP', 'TMP', 'TMPDIR', 'XDG_CACHE_HOME', 'MPLCONFIGDIR'):
    folder = ROOT / 'runtime' / 'statistics_cache'
    folder.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(folder)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

def norm(path):
    return Path(str(Path(path).resolve()).removeprefix('\\\\?\\'))

def audit_guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        p = norm(os.fsdecode(args[0])); mode, flags = args[1], args[2] or 0
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        if writing and not p.is_relative_to(norm(ROOT)):
            raise PermissionError('Statistics write outside independent root: ' + str(p))
        source = norm(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
        if not writing and p.is_relative_to(source) and not p.is_relative_to(source / '.venv'):
            raise PermissionError('Statistics may not read the source project: ' + str(p))
    elif event in ('os.mkdir', 'os.remove', 'os.rmdir', 'os.chmod', 'os.utime'):
        if isinstance(args[0], (str, bytes, os.PathLike)) and not norm(os.fsdecode(args[0])).is_relative_to(norm(ROOT)):
            raise PermissionError('Statistics mutation outside independent root')
    elif event in ('os.rename', 'os.link', 'os.symlink'):
        for value in args[:2]:
            if isinstance(value, (str, bytes, os.PathLike)) and not norm(os.fsdecode(value)).is_relative_to(norm(ROOT)):
                raise PermissionError('Statistics move/link outside independent root')
sys.addaudithook(audit_guard)
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

CONDITIONS = ('A', 'B', 'C', 'D', 'E')
SEEDS = tuple(range(20260904, 20260909))
COMBINATIONS = ('001', '010', '100', '011', '101', '110', '111')
RATES = ('rate10', 'rate30', 'rate50', 'rate70', 'rate90')
N_BOOT = 2000
BOOT_SEED = 20261102
METRICS = ('AUPRC', 'Brier')
CONTRASTS = {
    'missing_training_attention_off_C_minus_A': np.array([-1, 0, 1, 0, 0]),
    'missing_training_attention_on_D_minus_B': np.array([0, -1, 0, 1, 0]),
    'attention_complete_training_B_minus_A': np.array([-1, 1, 0, 0, 0]),
    'attention_missing_training_D_minus_C': np.array([0, 0, -1, 1, 0]),
    'interaction_D_minus_C_minus_B_plus_A': np.array([1, -1, -1, 1, 0]),
    'consistency_E_minus_D': np.array([0, 0, 0, -1, 1]),
}
IDENTITY = ('sample_id_hash', 'subject_id', 'hadm_id', 'label')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def weighted_scores(y, probability, case_weights):
    """AP with ties grouped exactly; Brier uses all cluster-expanded admissions.

    Rows of case_weights are patient-bootstrap multiplicities mapped to cases.
    This equals explicitly duplicating every admission of every selected patient.
    """
    y = np.asarray(y, dtype=np.float64)
    probability = np.asarray(probability, dtype=np.float64)
    w = np.asarray(case_weights, dtype=np.float64)
    require(w.ndim == 2 and w.shape[1] == len(y), 'Bootstrap weight shape')
    require(np.all(w >= 0) and np.isfinite(w).all(), 'Invalid bootstrap weights')
    order = np.argsort(-probability, kind='stable')
    pred, labels, weights = probability[order], y[order], w[:, order]
    ends = np.r_[np.flatnonzero(pred[1:] != pred[:-1]), len(pred) - 1]
    tp = np.cumsum(weights * labels, axis=1)[:, ends]
    total = np.cumsum(weights, axis=1)[:, ends]
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    increments = np.diff(np.c_[np.zeros(len(w)), tp], axis=1)
    positive = np.sum(w * y, axis=1)
    denominator = np.sum(w, axis=1)
    require(np.all(positive > 0) and np.all(denominator > 0), 'Uninformative bootstrap replicate')
    ap = np.sum(increments * precision, axis=1) / positive
    br = np.sum(w * (probability - y) ** 2, axis=1) / denominator
    return np.column_stack((ap, br))


def paired_inputs(frame):
    """Validate exact case/label/mask pairing, then provide aligned probability arrays."""
    needed = {'condition', 'seed', 'split', *IDENTITY, 'probability', 'combination', 'protocol', 'setting'}
    require(needed.issubset(frame.columns), 'Prediction columns missing: ' + str(needed - set(frame.columns)))
    frame = frame.copy()
    require(frame[list(needed)].notna().all().all(), 'Missing prediction or identity values')
    for name in ('condition', 'split', 'sample_id_hash', 'combination', 'protocol', 'setting'):
        frame[name] = frame[name].astype(str)
    require(set(frame.condition) == set(CONDITIONS), 'Exactly conditions A-E required')
    require(set(frame.seed) == set(SEEDS), 'Exactly five registered seeds required')
    require(set(frame.split) == {'validation', 'test'}, 'Exactly validation/test final evaluation required')
    require(set(frame.protocol) == {'7comb', 'missing_rate'}, 'Unexpected evaluation protocol')
    require(set(frame.combination).issubset(COMBINATIONS), 'Illegal combination (including 000)')
    require(frame.label.isin([0, 1]).all(), 'Label must be binary')
    require(np.isfinite(frame.probability.to_numpy()).all() and frame.probability.between(0, 1).all(), 'Invalid probability')
    key = ['condition', 'seed', 'split', 'protocol', 'setting', 'sample_id_hash']
    require(not frame.duplicated(key).any(), 'Duplicate prediction row')
    outputs, receipts = {}, []
    for split_index, split in enumerate(('validation', 'test')):
        part = frame[frame.split.eq(split)]
        raw_scopes = (*COMBINATIONS, *RATES) if split == 'test' else COMBINATIONS
        expected_pairs = {('7comb', c) for c in COMBINATIONS} | ({('missing_rate', r) for r in RATES} if split == 'test' else set())
        require(set(zip(part.protocol, part.setting)) == expected_pairs, 'Protocol coverage mismatch in ' + split)
        reference = part[part.condition.eq('A') & part.seed.eq(SEEDS[0]) & part.protocol.eq('7comb') & part.setting.eq('001')].sort_values('sample_id_hash')
        require(len(reference) > 1 and reference.sample_id_hash.is_unique, 'Missing canonical case set')
        require(not reference.duplicated(['subject_id', 'hadm_id']).any() and reference.hadm_id.is_unique, 'Admission identity duplicated')
        require(set(reference.label) == {0, 1}, 'Both outcome classes required')
        canonical = reference[list(IDENTITY)].reset_index(drop=True)
        ids = canonical.sample_id_hash.tolist()
        n = len(ids)
        probability = np.empty((5, 5, len(raw_scopes), n), dtype=np.float64)
        masks = {}
        for ci, condition in enumerate(CONDITIONS):
            for si, seed in enumerate(SEEDS):
                for gi, scope in enumerate(raw_scopes):
                    protocol = '7comb' if scope in COMBINATIONS else 'missing_rate'
                    x = part[part.condition.eq(condition) & part.seed.eq(seed) & part.protocol.eq(protocol) & part.setting.eq(scope)].sort_values('sample_id_hash').reset_index(drop=True)
                    require(len(x) == n, f'Case count mismatch {split}/{condition}/{seed}/{scope}')
                    for col in IDENTITY:
                        require(np.array_equal(x[col].to_numpy(), canonical[col].to_numpy()), f'Identity/label mismatch {split}/{condition}/{seed}/{scope}/{col}')
                    codes = x.combination.to_numpy(dtype=str)
                    if scope in COMBINATIONS:
                        require(np.all(codes == scope), 'Seven-combination setting mismatch')
                    if scope not in masks:
                        masks[scope] = codes
                    require(np.array_equal(codes, masks[scope]), f'Mask differs between methods/seeds at {scope}')
                    probability[ci, si, gi] = x.probability.to_numpy(dtype=np.float64)
        require(len(part) == 25 * len(raw_scopes) * n, 'Unexpected rows outside planned tasks')
        if split == 'test':
            previous = np.zeros(n, dtype=bool)
            for scope in RATES:
                rate = int(scope.removeprefix('rate')) / 100
                now = masks[scope] != '111'
                require(int(now.sum()) == int(np.floor(n * rate + .5)), 'Missing-rate count mismatch: ' + scope)
                require(np.all(~previous | now), 'Missing-rate masks are not nested')
                if previous.any():
                    require(np.array_equal(masks[scope][previous], old_codes[previous]), 'Missing pattern changed for nested cases')
                previous, old_codes = now, masks[scope]
        patient, membership = np.unique(canonical.subject_id.to_numpy(), return_inverse=True)
        for scope in raw_scopes:
            digest = hashlib.sha256('\n'.join(f'{key}|{mask}' for key, mask in zip(ids, masks[scope])).encode()).hexdigest()
            receipts.append(dict(split=split, scope=scope, admissions=n, patients=len(patient), paired_conditions=5, paired_seeds=5, sample_mask_sha256=digest))
        outputs[split] = dict(canonical=canonical, probabilities=probability, scopes=raw_scopes, labels=canonical.label.to_numpy(dtype=np.float64), patient_ids=patient, membership=membership, split_index=split_index)
    require(not set(outputs['validation']['patient_ids']).intersection(outputs['test']['patient_ids']), 'Validation/test patient overlap')
    return outputs, receipts


def patient_weights(labels, membership, n_patients, repetitions, split_index):
    rng = np.random.default_rng(np.random.SeedSequence([BOOT_SEED, split_index]))
    accepted, rejected, remaining = [], 0, repetitions
    while remaining:
        counts = rng.multinomial(n_patients, np.full(n_patients, 1 / n_patients), size=remaining)
        w = counts[:, membership]
        pos = w @ labels
        neg = w @ (1 - labels)
        ok = (pos > 0) & (neg > 0)
        accepted.append(counts[ok]); rejected += int((~ok).sum()); remaining -= int(ok.sum())
        require(rejected < max(10000, repetitions * 10), 'Too many one-class patient bootstrap resamples')
    counts = np.concatenate(accepted, axis=0).astype(np.int32)
    return counts, counts[:, membership], rejected


def analyze_split(split, data, repetitions=N_BOOT):
    """Return point/per-replicate metrics; no I/O and no model access."""
    y, prob = data['labels'], data['probabilities']
    counts, weights, rejected = patient_weights(y, data['membership'], len(data['patient_ids']), repetitions, data['split_index'])
    scopes = list(data['scopes']) + ['macro6', 'macro7']
    points = np.zeros((5, 5, len(scopes), 2))
    boot = np.zeros((repetitions, 5, 5, len(scopes), 2))
    for ci in range(5):
        for si in range(5):
            for gi, scope in enumerate(data['scopes']):
                p = prob[ci, si, gi]
                points[ci, si, gi] = (average_precision_score(y, p), brier_score_loss(y, p))
                boot[:, ci, si, gi] = weighted_scores(y, p, weights)
    points[:, :, -2] = points[:, :, :6].mean(axis=2)
    points[:, :, -1] = points[:, :, :7].mean(axis=2)
    boot[:, :, :, -2] = boot[:, :, :, :6].mean(axis=3)
    boot[:, :, :, -1] = boot[:, :, :, :7].mean(axis=3)
    require(np.isfinite(points).all() and np.isfinite(boot).all(), 'Nonfinite statistical output')
    require(np.all((points >= 0) & (points <= 1)) and np.all((boot >= -1e-12) & (boot <= 1 + 1e-12)), 'Metric range violation')
    per_seed, summary, model_ci, contrasts = [], [], [], []
    means = points.mean(axis=1); sd = points.std(axis=1, ddof=1)
    boot_means = boot.mean(axis=2)
    for ci, condition in enumerate(CONDITIONS):
        for gi, scope in enumerate(scopes):
            common = dict(split=split, scope=scope, condition=condition, admissions=len(y), patients=len(data['patient_ids']), scope_role='primary' if scope == 'macro6' else 'secondary_descriptive')
            for si, seed in enumerate(SEEDS):
                per_seed.append(dict(**common, seed=seed, AUPRC=float(points[ci, si, gi, 0]), Brier=float(points[ci, si, gi, 1])))
            for mi, metric in enumerate(METRICS):
                summary.append(dict(**common, metric=metric, mean=float(means[ci, gi, mi]), sample_sd=float(sd[ci, gi, mi]), seeds=5))
                lo, hi = np.quantile(boot_means[:, ci, gi, mi], [.025, .975])
                model_ci.append(dict(**common, metric=metric, estimate=float(means[ci, gi, mi]), ci_lower=float(lo), ci_upper=float(hi), bootstrap_replicates=repetitions, bootstrap_unit='subject_id_cluster', seed_uncertainty_included=False))
    for name, coeff in CONTRASTS.items():
        delta = np.einsum('c,cgm->gm', coeff, means)
        samples = np.einsum('c,rcgm->rgm', coeff, boot_means)
        for gi, scope in enumerate(scopes):
            for mi, metric in enumerate(METRICS):
                lo, hi = np.quantile(samples[:, gi, mi], [.025, .975])
                contrasts.append(dict(split=split, scope=scope, contrast=name, metric=metric, estimate=float(delta[gi, mi]), ci_lower=float(lo), ci_upper=float(hi), estimate_percentage_points=float(100*delta[gi, mi]), ci_lower_percentage_points=float(100*lo), ci_upper_percentage_points=float(100*hi), favorable_direction='positive' if metric == 'AUPRC' else 'negative', scope_role='primary' if scope == 'macro6' else 'secondary_descriptive', ci_contains_zero=bool(lo <= 0 <= hi), equivalence_inferred=False, bootstrap_replicates=repetitions, patients=len(data['patient_ids']), admissions=len(y)))
    return dict(per_seed=per_seed, summary=summary, model_ci=model_ci, contrasts=contrasts, cluster_counts=counts, scopes=scopes, bootstrap_means=boot_means, rejected=rejected)


def schema_selftest():
    rng = np.random.default_rng(553)
    rows = []
    n = 12
    y = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    for split_index, split in enumerate(('validation', 'test')):
        keys = [f'SYNTHETIC_{split}_{i:03}' for i in range(n)]
        subject = np.array([0,0,1,2,3,3,4,5,6,7,8,8]) + 1000 * (split_index + 1)
        hadm = np.arange(n) + 10000 * (split_index + 1)
        raw_scopes = (*COMBINATIONS, *RATES) if split == 'test' else COMBINATIONS
        probability = np.clip(rng.uniform(.1, .9, (5, 7, n)), .01, .99)
        for ci, condition in enumerate(CONDITIONS):
            for si, seed in enumerate(SEEDS):
                for scope in raw_scopes:
                    if scope in COMBINATIONS:
                        codes = np.full(n, scope)
                    else:
                        count = int(np.floor(n * int(scope[4:]) / 100 + .5))
                        codes = np.array([COMBINATIONS[i % 6] if i < count else '111' for i in range(n)])
                    for i in range(n):
                        value = probability[si, COMBINATIONS.index(codes[i]), i]
                        if condition in ('C', 'D', 'E'):
                            value = (value + y[i]) / 2
                        rows.append(dict(condition=condition, seed=seed, split=split, sample_id_hash=keys[i], subject_id=int(subject[i]), hadm_id=int(hadm[i]), label=int(y[i]), probability=float(value), combination=codes[i], protocol='7comb' if scope in COMBINATIONS else 'missing_rate', setting=scope))
    frame = pd.DataFrame(rows)
    data, receipts = paired_inputs(frame)
    result = analyze_split('validation', data['validation'], repetitions=20)
    require(len(result['per_seed']) == 25 * 9, 'Synthetic scope count')
    require(len(result['contrasts']) == 6 * 9 * 2, 'Synthetic contrast count')
    for row in result['contrasts']:
        if row['contrast'] in ('attention_complete_training_B_minus_A', 'attention_missing_training_D_minus_C', 'interaction_D_minus_C_minus_B_plus_A', 'consistency_E_minus_D'):
            require(max(abs(row[k]) for k in ('estimate','ci_lower','ci_upper')) < 1e-12, 'Synthetic matched contrasts not zero')
        elif row['metric'] == 'Brier':
            require(row['estimate'] < 0, 'Synthetic known Brier improvement sign wrong')
    raw = pd.DataFrame(result['per_seed'])
    for condition in CONDITIONS:
        for seed in SEEDS:
            a = raw[raw.condition.eq(condition) & raw.seed.eq(seed)]
            expected = a[a.scope.isin(COMBINATIONS[:6])][['AUPRC','Brier']].mean().to_numpy()
            actual = a[a.scope.eq('macro6')][['AUPRC','Brier']].iloc[0].to_numpy()
            require(np.allclose(expected, actual, atol=1e-12), 'Macro6 aggregation incorrect')
    bad = frame.copy()
    pos = bad.index[bad.condition.eq('B') & bad.split.eq('validation')][0]
    bad.loc[pos, 'subject_id'] += 99
    try:
        paired_inputs(bad)
    except RuntimeError as exc:
        require('Identity/label mismatch' in str(exc), 'Unexpected alignment rejection')
    else:
        raise RuntimeError('Synthetic identity corruption was accepted')
    return dict(schema_alignment=True, malformed_identity_rejected=True, matched_zero_contrasts=True, brier_contrast_sign=True, macro6_not_pooled=True, synthetic_prediction_rows=len(frame), paired_scope_receipts=len(receipts))


def selftest():
    rng = np.random.default_rng(893)
    largest = 0.0
    for size in (12, 37, 128):
        y = np.r_[0, 1, rng.integers(0, 2, size - 2)].astype(float)
        for p in (rng.random(size), np.round(rng.random(size), 1)):
            weights = rng.integers(0, 5, size=(20, size)); weights[:, :2] += 1
            actual = weighted_scores(y, p, weights)
            expected = np.array([[average_precision_score(y, p, sample_weight=w), brier_score_loss(y, p, sample_weight=w)] for w in weights])
            largest = max(largest, float(np.abs(actual - expected).max()))
            require(np.allclose(actual, expected, rtol=0, atol=1e-12), 'Synthetic weighted AP/Brier test failed')
    y = np.array([0., 1., 1., 0., 1.]); p = np.array([.4, .4, .7, .2, .9]); members = np.array([0, 0, 1, 2, 2]); counts = np.array([2, 0, 1]); weights = counts[members]
    expanded = np.repeat(np.arange(len(y)), weights)
    expected = np.array([average_precision_score(y[expanded], p[expanded]), brier_score_loss(y[expanded], p[expanded])])
    require(np.allclose(weighted_scores(y, p, weights[None])[0], expected, atol=1e-12), 'Patient-cluster repeated admissions test failed')
    c, w, rejected = patient_weights(y, members, 3, 20, 0)
    require(np.array_equal(w[:, 0], w[:, 1]) and np.array_equal(w[:, 3], w[:, 4]), 'Patient members were resampled independently')
    c2, w2, _ = patient_weights(y, members, 3, 20, 0)
    require(np.array_equal(c, c2), 'Bootstrap reproducibility failed')
    schema_results = schema_selftest()
    result = dict(schema_results, status='PASS_SYNTHETIC_ONLY', max_weighted_metric_error=largest, ties_verified=True, zero_case_weights_verified=True, duplicated_admissions_clustered=True, bootstrap_reproducible=True, clinical_results_loaded=False, training_run=False)
    save_json(ROOT/'runtime/statistics_smoke/selftest.json', result)
    print(json.dumps(result))


def main():
    metadata_path = ROOT/'results/EVALUATION_COMPLETE.json'
    lock_path = ROOT/'configs/FINAL_CHECKPOINT_LOCK.json'
    require(metadata_path.is_file() and lock_path.is_file(), 'Evaluation/freeze not complete; statistical analysis refused')
    metadata, lock = load_json(metadata_path), load_json(lock_path)
    require(metadata.get('status') == 'COMPLETE', 'Evaluation completion status missing')
    require(lock.get('status') == 'ALL_25_CONDITIONS_FROZEN' and len(lock.get('checkpoints', [])) == 25, 'All 25 conditions must be frozen')
    lock_hash = sha(lock_path)
    require(metadata.get('final_checkpoint_lock_sha256') == lock_hash, 'Evaluation does not bind to final checkpoint lock')
    require((ROOT/'configs/FINAL_CHECKPOINT_LOCK.sha256').read_text().strip().split()[0].lower() == lock_hash, 'Final checkpoint lock SHA256 mismatch')
    destination = ROOT/'statistics'; destination.mkdir(parents=True, exist_ok=True)
    require(not (destination/'STATISTICS_COMPLETE.json').exists(), 'Completed statistical results are immutable; refusing overwrite')
    source = ROOT/'results/all_predictions.parquet'
    frame = pd.read_parquet(source)
    aligned, receipts = paired_inputs(frame)
    tables = {key: [] for key in ('per_seed', 'summary', 'model_ci', 'contrasts')}
    analyses = {}
    for split, data in aligned.items():
        print('Patient-cluster bootstrap: ' + split, flush=True)
        result = analyze_split(split, data)
        for key in tables: tables[key].extend(result[key])
        np.savez_compressed(destination/f'bootstrap_{split}.npz', patient_ids=data['patient_ids'], sample_id_hash=data['canonical'].sample_id_hash.to_numpy(dtype=str), case_patient_index=data['membership'], cluster_counts=result['cluster_counts'], scopes=np.array(result['scopes']), conditions=np.array(CONDITIONS), metrics=np.array(METRICS), five_seed_mean=result['bootstrap_means'])
        analyses[split] = dict(admissions=len(data['labels']), patients=len(data['patient_ids']), scopes=result['scopes'], rejected_one_class_resamples=result['rejected'], resampling_seed_sequence=[BOOT_SEED, data['split_index']])
    names = {'per_seed':'per_seed_metrics.csv','summary':'metric_summary.csv','model_ci':'cluster_ci_models.csv','contrasts':'cluster_ci_contrasts.csv'}
    for key, name in names.items(): pd.DataFrame(tables[key]).to_csv(destination/name, index=False, encoding='utf-8-sig')
    pd.DataFrame(receipts).to_csv(destination/'patient_mask_pairing_audit.csv', index=False, encoding='utf-8-sig')
    note = '''# P1-08 statistical specification\n\nAll metrics are computed separately by condition, seed and input setting. Macro6 is the arithmetic mean of six missing-combination metrics; macro7 averages all seven. Neither is a pooled AP. Five-seed SD uses ddof=1.\n\nThe bootstrap unit is subject_id. Each resampled patient's complete set of admissions is retained with the same multiplicity. The same patient draw is paired across conditions, all five seeds and all masks within a split. In each replicate, metrics are computed per seed and then averaged over the fixed five seeds. Seeds are not independently resampled; intervals quantify patient-sampling uncertainty conditional on these five seeds. Admission-level metrics remain admission-weighted; clustering does not replace patients by averaged labels/probabilities.\n\nExactly 2,000 valid replicates per split; percentile 95% intervals. RNG uses SeedSequence([20261102, split_index]), validation index 0, test index 1. Resamples without both label classes are redrawn and counted. Exact probability ties are grouped for weighted average precision, matching sklearn.\n\nPrespecified contrasts: C-A, D-B, B-A, D-C, (D-C)-(B-A), E-D. All retain uniform zeroing of unavailable content; E-D isolates the prespecified consistency term. Positive AP differences and negative Brier differences favor the first condition; interaction sign indicates change in the attention-mask effect under missing-input training.\n\nMacro6 is the primary scope. Macro7, complete 111, individual combinations and frozen missing-rate conditions are secondary descriptive scopes. Both raw differences and percentage-point-scaled differences are provided. These are estimation intervals, with no multiplicity-adjusted significance claims and no added hypotheses. An interval crossing zero does not establish equivalence or absence of usefulness.\n\nValidation remains internal descriptive evidence used in training control. The test partition was historically exposed in earlier project work, so these results are additional internal ablations, not a new untouched external confirmation. No test-dependent model selection is performed here.\n'''
    (destination/'bootstrap_method.md').write_text(note,encoding='utf-8')
    complete = dict(status='COMPLETE', fixed_conditions=list(CONDITIONS), seeds=list(SEEDS), bootstrap_replicates=N_BOOT, bootstrap_seed=BOOT_SEED, primary_scope='macro6', splits=analyses, prediction_rows=len(frame), prediction_sha256=sha(source), final_checkpoint_lock_sha256=lock_hash, no_training=True, no_model_loading=True, no_configuration_selection=True, data_pairing_passed=True, contrast_names=list(CONTRASTS), tables={name:len(tables[key]) for key,name in names.items()}, files={p.name:sha(p) for p in sorted(destination.iterdir()) if p.is_file() and p.name!='STATISTICS_COMPLETE.json'})
    save_json(destination/'STATISTICS_COMPLETE.json',complete)
    print(json.dumps({k:complete[k] for k in ('status','prediction_rows','tables')}))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--selftest',action='store_true'); args=ap.parse_args()
    if args.selftest: selftest()
    else: main()
