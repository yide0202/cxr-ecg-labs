"""Step107: fixed-case, official Captum/SHAP explanations; no training or selection.

Run only after Step106 PASS. Frozen runs/caches remain read-only. This module also
provides frozen model adapters for the separately scheduled efficiency script.
"""
from pathlib import Path
import sys, os, json, hashlib, warnings
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'runtime/u14_dependencies'))
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT / 'runtime/u14_dependencies/numba_cache'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runtime/u14_dependencies/matplotlib_cache'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from common import *
import torch
from torch import nn
from scipy.special import expit

MODALITIES = ('cxr', 'ecg', 'labs')
DIMS = {'cxr': 2048, 'ecg': 320, 'labs': 128}
SOURCE = {'C2': ('cxr', '100'), 'E0': ('ecg', '010'), 'Labs': ('labs', '001')}
ZERO = {'zerofill_concat': 'complete_concat', 'zerofill_weighted': 'weighted_fusion',
        'zerofill_transformer': 'complete_transformer'}
DEP_HASHES = {
    'captum/attr/_core/layer/grad_cam.py': 'e637235ffcde3d97c60562645f161ef26ea48de4a88c56ca939ff498bed4ad64',
    'captum/attr/_core/integrated_gradients.py': '1bee5bcc801038e4bd73da2ba24cdac8e3dfc9a4319848588998c0db535d0f3f',
    'shap/explainers/_kernel.py': '144124603c491003064872ab7ec0a9102500776f89a32bd827d28936c65043e0',
    'shap/utils/_legacy.py': 'bd8e1369b741cbe0bbf04381b89ceaf8ff0dc1a415735c64c9602046a64f8ef9',
    'fvcore/nn/flop_count.py': 'b5a02604a883bcda75deb918d68639d207c433938cf27e7034dd6de26a2956ba',
    'fvcore/nn/jit_handles.py': 'ef3a1d20ccad504bfdab7d2a127bce9483de1125d170d915d22f4addbc36c129',
}


def dependencies():
    import importlib.metadata as metadata
    pinned = {'captum': '0.9.0', 'shap': '0.52.0', 'fvcore': '0.1.5.post20221221'}
    for name, version in pinned.items():
        check(metadata.version(name) == version, 'U14 dependency version changed: ' + name)
    for rel, expected in DEP_HASHES.items():
        check(sha(ROOT / 'runtime/u14_dependencies' / rel) == expected, 'Official source changed: ' + rel)
    return {'versions': pinned, 'source_sha256': DEP_HASHES,
            'distribution_receipt_sha256': sha(ROOT / '00_sources/u14/dependency_install_report.json')}


def verify_plan():
    plan = read(ROOT / '05_configs/u14_plan.json')
    check(plan['status'] == 'LOCKED_U14_ANALYSIS_ONLY' and plan['formal_final_lock_sha256'] == LOCK_SHA,
          'Wrong U14 analysis plan')
    p = plan['interpretation']
    check(p['models'] == ['proposed', 'weighted_fusion'] and p['seed'] == SEEDS[0],
          'Interpretation model/seed changed')
    check('128' in p['ecg'] and '512' in p['labs'] and 'first32' in p['labs'],
          'Interpretation budget changed')
    return plan


def frozen_digest(model):
    from trainer import state_digest
    return state_digest(model)


class SourceFeatureHead(nn.Module):
    def __init__(self, modality, head):
        super().__init__(); self.modality, self.head = modality, head
    def forward(self, features, mask):
        return self.head(features[self.modality]).reshape(len(mask))


def load_fixed_model(method, seed, combination='111', device='cuda', encoders=None):
    """Load only registered formal fusion or source head; no inference/data side effects."""
    from encoders import build_encoders, sources_for
    from experiment_spec import configs as core_configs
    from baselines_spec import configs as direct_configs
    if method in SOURCE:
        encoders = build_encoders('C2', seed) if encoders is None else encoders
        modality, code = SOURCE[method]
        source = sources_for('C2', seed)[modality]
        model = SourceFeatureHead(modality, encoders[modality].output_head)
        binding = {'checkpoint': source['checkpoint'], 'sha256': source['checkpoint_sha256'],
                   'seed': seed, 'origin': 'registered_frozen_source_encoder'}
    else:
        candidate = ZERO.get(method, method)
        if candidate == 'combination_specific': candidate = 'combination_' + combination
        matches = [cfg for cfg in core_configs() + direct_configs()
                   if cfg['candidate_id'] == candidate and cfg['seed'] == seed]
        check(len(matches) == 1, 'Ambiguous formal model binding')
        cfg = matches[0]; run = ROOT / cfg['run_relpath']; checkpoint = run / 'best.ckpt'
        manifest = read(run / 'run_manifest.json')
        check(manifest['status'] == 'COMPLETE' and manifest['seed'] == seed, 'Incomplete/wrong-seed run')
        check(read(run / 'config.yaml') == cfg, 'Run config mismatch')
        check(sha(checkpoint) == manifest['artifacts']['best.ckpt'], 'Checkpoint hash mismatch')
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        check(state['config'] == cfg, 'Checkpoint config differs')
        if cfg['stage'] == 13:
            from baselines_trainer import make_model
            model = make_model(cfg, device='cpu')
        else:
            from masked_transformer import CompleteModel
            model = CompleteModel(cfg, encoders=None)
        model.load_state_dict(state['model'], strict=True)
        del state
        if method in ZERO:
            from baselines_models import ZeroFillAdapter
            model = ZeroFillAdapter(model.fusion)
        binding = {'checkpoint': str(checkpoint.relative_to(ROOT)).replace('\\', '/'),
                   'sha256': manifest['artifacts']['best.ckpt'], 'seed': seed,
                   'origin': 'mainline_retrain_v2', 'run_id': cfg['run_id']}
    model = model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    check(not any(p.requires_grad for p in model.parameters()), 'Interpretation model unexpectedly unfrozen')
    return model, binding


def mask_tensor(code, batch, device):
    return torch.tensor([[bit == '1' for bit in code]], device=device, dtype=torch.bool).expand(batch, -1)


def feature_inputs(encoders, raw):
    with torch.no_grad():
        return {m: encoders[m](raw[m]).detach() for m in MODALITIES}


def write_npz(rel, **arrays):
    path = target(rel); check(not path.exists(), 'Refusing attribution overwrite')
    check(all(np.isfinite(x).all() for x in arrays.values() if np.issubdtype(np.asarray(x).dtype, np.number)),
          'Nonfinite saved attribution')
    with path.open('xb') as stream: np.savez_compressed(stream, **arrays)
    return path


def selected_cases(predictions):
    q = predictions[(predictions.model == 'proposed') & (predictions.seed == SEEDS[0]) &
                    (predictions.suite == '7comb') & (predictions['mask'] == '111')].copy()
    check(q.sample_id_hash.is_unique and len(q) == 251, 'Invalid case-selection input')
    q = q.sort_values('sample_id_hash', kind='stable')
    q['predicted'] = q.probability.ge(.5).astype(int)
    q['category'] = np.select([(q.label == 1) & (q.predicted == 1), (q.label == 0) & (q.predicted == 0),
                               (q.label == 0) & (q.predicted == 1)], ['TP', 'TN', 'FP'], default='FN')
    selected, coverage = {}, []
    for category in ('TP', 'TN', 'FP', 'FN'):
        subset = q[q.category == category]
        key = str(subset.sample_id_hash.iloc[0]) if len(subset) else None
        coverage.append({'category': category, 'available': len(subset), 'selected_hash': key})
        if key is not None: selected.setdefault(key, []).append(category)
    sources = predictions[(predictions.model.isin(SOURCE)) & (predictions.seed == SEEDS[0]) &
                          (predictions.suite == 'source')]
    p = sources.pivot(index='sample_id_hash', columns='model', values='probability').reindex(q.sample_id_hash)
    check(p.shape == (251, 3) and p.notna().all().all(), 'Source conflict identity mismatch')
    conflict = p.ge(.5).nunique(axis=1).gt(1)
    key = str(p.index[conflict][0]) if conflict.any() else None
    coverage.append({'category': 'source_threshold_conflict', 'available': int(conflict.sum()), 'selected_hash': key})
    if key is not None: selected.setdefault(key, []).append('source_threshold_conflict')
    check(0 < len(selected) <= 5, 'Case selection count outside locked budget')
    rows = q.set_index('sample_id_hash').loc[list(selected)].reset_index()
    rows['selection_categories'] = rows.sample_id_hash.map(lambda key: '|'.join(selected[key]))
    return rows, coverage, p


def error_index(predictions):
    f = predictions[['task_id', 'model', 'seed', 'sample_id_hash', 'subject_id', 'hadm_id',
                     'label', 'probability', 'mask', 'protocol', 'suite', 'missing_rate']].copy()
    f['predicted_label'] = f.probability.ge(.5).astype(int)
    f['error_type'] = np.where(f.label.eq(1), 'FN', 'FP')
    f = f[f.predicted_label.ne(f.label)]
    save_csv('07_analysis/errors/error_case_index.csv', f)
    return len(f)


def leave_one_out(predictions):
    rows, stats = [], []
    for method in MISSING_METHODS:
        for seed in SEEDS:
            f = predictions[(predictions.model == method) & (predictions.seed == seed) & (predictions.suite == '7comb')]
            full = f[f['mask'] == '111'].sort_values('sample_id_hash').set_index('sample_id_hash')
            for modality, code in zip(MODALITIES, ('011', '101', '110')):
                partial = f[f['mask'] == code].set_index('sample_id_hash').reindex(full.index)
                check(len(full) == 251 and partial.label.notna().all() and np.array_equal(full.label, partial.label),
                      'Leave-one-out patient/label mismatch')
                g = full[['subject_id', 'hadm_id', 'label']].reset_index()
                g['model'], g['seed'], g['removed_modality'], g['partial_mask'] = method, seed, modality, code
                g['full_probability'], g['partial_probability'] = full.probability.to_numpy(), partial.probability.to_numpy()
                g['probability_change_full_minus_partial'] = g.full_probability - g.partial_probability
                rows.append(g)
                a, b = metric_values(full.label, full.logit), metric_values(partial.label, partial.logit)
                stats.append({'model': method, 'seed': seed, 'removed_modality': modality, 'partial_mask': code,
                              'n': len(full), 'AUPRC_full_minus_partial': a['AUPRC'] - b['AUPRC'],
                              'Brier_partial_minus_full': b['Brier'] - a['Brier'],
                              'mean_probability_change': float(g.probability_change_full_minus_partial.mean())})
    frame = pd.concat(rows, ignore_index=True)
    path = target('07_analysis/interpretability/leave_one_out_predictions.parquet')
    check(not path.exists(), 'Refusing LOO overwrite'); frame.to_parquet(path, index=False)
    summary = pd.DataFrame(stats); save_csv('07_analysis/interpretability/leave_one_out_metrics.csv', summary)
    return len(frame), summary


def plot_case(prefix, raw_cxr, cam, ig, shap_values, feature_names, code, ecg_tick_bins=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 300})
    fig, grid = plt.subplots(2, 2, figsize=(7.0, 5.8))
    axes = grid.ravel()
    if code[0] == '1':
        pixel = np.transpose(raw_cxr, (1, 2, 0)) * np.array([.229, .224, .225]) + np.array([.485, .456, .406])
        axes[0].imshow(np.clip(pixel, 0, 1)); peak = float(np.max(cam))
        if peak > 0: axes[0].imshow(cam / peak, cmap='magma', alpha=.48, vmin=0, vmax=1)
        else: axes[0].text(.5, .03, 'No positive GradCAM activation', transform=axes[0].transAxes,
                           ha='center', va='bottom', color='white', fontsize=7)
        axes[0].axis('off'); axes[0].set_xlabel('CXR positive death-logit GradCAM')
    else:
        axes[0].text(.5, .5, 'CXR unavailable\nAttribution = 0', ha='center', va='center'); axes[0].axis('off')
    if code[1] == '1':
        names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        magnitude = np.abs(ig).sum(axis=1)
        axes[1].barh(names[::-1], magnitude[::-1], color='#0072B2'); axes[1].set_xlabel('Sum |IG| per lead')
        if ecg_tick_bins is not None:
            from matplotlib.ticker import MaxNLocator
            axes[1].xaxis.set_major_locator(MaxNLocator(nbins=ecg_tick_bins))
        temporal = ig.reshape(12, 100, 50).sum(axis=2)
        bound = float(np.abs(temporal).max()) or 1.
        image = axes[2].imshow(temporal, aspect='auto', cmap='RdBu_r', vmin=-bound, vmax=bound,
                               extent=(0, 10, 12, 0))
        axes[2].set_yticks(np.arange(12) + .5, names); axes[2].set_xlabel('ECG time (seconds)')
        fig.colorbar(image, ax=axes[2], fraction=.04, label='Signed IG / 0.1 s')
    else:
        for ax in axes[1:3]:
            ax.text(.5, .5, 'ECG unavailable\nAttribution = 0', ha='center', va='center'); ax.axis('off')
    if code[2] == '1':
        ix = np.argsort(np.abs(shap_values), kind='stable')[-10:]
        labels = [str(feature_names[i])[:26] for i in ix]
        axes[3].barh(labels, shap_values[ix], color=['#D55E00' if v > 0 else '#0072B2' for v in shap_values[ix]])
        axes[3].axvline(0, color='gray', linewidth=.5); axes[3].set_xlabel('Grouped Labs SHAP (logit)')
        axes[3].tick_params(axis='y', labelsize=7)
    else:
        axes[3].text(.5, .5, 'Labs unavailable\nAttribution = 0', ha='center', va='center'); axes[3].axis('off')
    fig.tight_layout(pad=1.1)
    paths = []
    for suffix in ('png', 'pdf'):
        path = target(prefix + '.' + suffix); check(not path.exists(), 'Refusing figure overwrite')
        fig.savefig(path, bbox_inches='tight', pad_inches=.06); paths.append(str(path.relative_to(ROOT)).replace('\\', '/'))
    plt.close(fig); return paths


def main():
    step_pass(106); verify_lock(); plan = verify_plan(); dependency_receipt = dependencies()
    check(not (ROOT / '07_analysis/interpretability/acceptance.json').exists(), 'Interpretation already completed')
    from captum.attr import LayerGradCam, LayerAttribution, IntegratedGradients
    import shap as shap_package
    from shap.utils._legacy import DenseData
    from encoders import build_encoders
    from cache_integrity import raw_cache
    from final_test_data import _raw_manifest
    from runtime import seed_all
    seed_all(SEEDS[0]); device = 'cuda'
    raw_cache('train'); _raw_manifest(LOCK_SHA)
    prediction_path = ROOT / '07_analysis/all_predictions.parquet'
    check(sha(prediction_path) == read(ROOT / '01_inventory/u14/step104_acceptance.json')['output_sha256'],
          'Unified predictions changed after Step104')
    predictions = pd.read_parquet(prediction_path)
    cases, selection_coverage, source_probability = selected_cases(predictions)
    save_csv('07_analysis/errors/selected_interpretation_cases.csv', cases)
    error_rows = error_index(predictions); loo_rows, loo = leave_one_out(predictions)
    train = pd.read_parquet(ROOT / '03_processed/train/cohort.parquet')
    test = pd.read_parquet(ROOT / '03_processed/test/cohort.parquet')
    test_index = {key: i for i, key in enumerate(test.sample_id_hash)}
    check(len(test_index) == len(test) and set(cases.sample_id_hash).issubset(test_index), 'Explanation sample alignment')
    raw_arrays = {m: np.load(ROOT / f'03_processed/test/{m}.npy', mmap_mode='r', allow_pickle=False) for m in MODALITIES}
    background_indices = train.sort_values('sample_id_hash', kind='stable').index[:32].to_numpy()
    train_labs = np.load(ROOT / '03_processed/train/labs.npy', mmap_mode='r', allow_pickle=False)
    background = np.array(train_labs[background_indices], dtype=np.float64, copy=True)
    check(background.shape == (32, 100) and np.isin(background[:, 50:], [0, 1]).all(), 'SHAP train background shape/indicators')
    dictionary_path = MAIN / '03_processed/labs/v2_storetime/labs_feature_dictionary.csv'
    dictionary = pd.read_csv(dictionary_path)
    names = dictionary['feature_name'].astype(str).tolist() if 'feature_name' in dictionary else dictionary['value_column'].astype(str).tolist()
    check(len(names) == 50, 'Labs feature dictionary length changed')
    groups = [np.array([i, i + 50]) for i in range(50)]
    background_data = DenseData(background, names, groups)
    encoders = build_encoders('C2', SEEDS[0]).to(device).eval().requires_grad_(False)
    encoder_before = frozen_digest(encoders)
    records, source_bindings, attrs, figure_records, all_warnings = [], {}, [], [], []
    models = {}
    for method in plan['interpretation']['models']:
        models[method], source_bindings[method] = load_fixed_model(method, SEEDS[0], device=device)
    model_before = {name: frozen_digest(model) for name, model in models.items()}
    for case in cases.itertuples(index=False):
        sample_hash = str(case.sample_id_hash); index = test_index[sample_hash]
        check(int(test.hospital_expire_flag.iloc[index]) == int(case.label), 'Case label/input mismatch')
        raw = {m: torch.from_numpy(np.array(a[index:index+1], copy=True)).to(device) for m, a in raw_arrays.items()}
        fixed_features = feature_inputs(encoders, raw)
        for method, model in models.items():
            codes = COMBINATIONS if method == 'proposed' else ['111']
            for code in codes:
                mask = mask_tensor(code, 1, device)
                with torch.no_grad(): logit = float(model(fixed_features, mask).item())
                stored = predictions[(predictions.model == method) & (predictions.seed == SEEDS[0]) &
                                     (predictions.sample_id_hash == sample_hash) & (predictions['mask'] == code) &
                                     (predictions.suite == ('7comb' if method == 'proposed' else 'complete'))]
                check(len(stored) == 1 and abs(logit - float(stored.logit.iloc[0])) < 2e-4,
                      'Raw-input explanation model does not match frozen prediction')
                cam = np.zeros((224, 224), np.float32); ecg_ig = np.zeros((12, 5000), np.float32)
                labs_phi = np.zeros(50, np.float64); ig_delta, shap_expected, shap_residual = None, None, None
                def forward_modality(x, modality):
                    features = {m: value.expand(len(x), -1) for m, value in fixed_features.items()}
                    features[modality] = encoders[modality](x)
                    return model(features, mask.expand(len(x), -1))
                if code[0] == '1':
                    gradcam = LayerGradCam(lambda x: forward_modality(x, 'cxr'), encoders['cxr'].backbone.layer4[-1])
                    with torch.enable_grad():
                        small = gradcam.attribute(raw['cxr'].detach().requires_grad_(True), relu_attributions=True)
                        cam = LayerAttribution.interpolate(small, (224, 224), interpolate_mode='bilinear').detach().cpu().numpy()[0, 0]
                if code[1] == '1':
                    integrator = IntegratedGradients(lambda x: forward_modality(x, 'ecg'))
                    with torch.enable_grad():
                        attribution, delta = integrator.attribute(raw['ecg'], baselines=torch.zeros_like(raw['ecg']),
                            n_steps=128, method='gausslegendre', internal_batch_size=16, return_convergence_delta=True)
                    ecg_ig = attribution.detach().cpu().numpy()[0]; ig_delta = float(delta.item())
                if code[2] == '1':
                    def labs_function(values):
                        values = np.asarray(values)
                        check(values.ndim == 2 and values.shape[1] == 100 and np.isin(values[:, 50:], [0, 1]).all(),
                              'Grouped SHAP produced invalid Labs indicators')
                        out = []
                        with torch.no_grad():
                            for start in range(0, len(values), 256):
                                x = torch.as_tensor(np.array(values[start:start+256], copy=True), device=device, dtype=torch.float32)
                                out.append(forward_modality(x, 'labs').cpu().numpy().astype(np.float64))
                        return np.concatenate(out)
                    np.random.seed(SEEDS[0])
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        explainer = shap_package.KernelExplainer(labs_function, background_data, link='identity')
                        labs_phi = np.asarray(explainer.shap_values(raw['labs'].cpu().numpy().astype(np.float64),
                            nsamples=512, l1_reg=0, silent=True), dtype=np.float64).reshape(50)
                    all_warnings.extend({'sample_id_hash': sample_hash, 'model': method, 'mask': code,
                                         'warning': str(item.message)} for item in caught)
                    shap_expected = float(explainer.expected_value)
                    shap_residual = float(labs_phi.sum() + shap_expected - logit)
                check(np.isfinite(cam).all() and np.isfinite(ecg_ig).all() and np.isfinite(labs_phi).all(), 'Nonfinite attribution')
                check(all(v is None or np.isfinite(v) for v in (ig_delta, shap_expected, shap_residual)),
                      'Nonfinite attribution numerical diagnostic')
                # Verify absent raw inputs cannot affect output, not just zero the displayed map.
                with torch.no_grad():
                    for mi, modality in enumerate(MODALITIES):
                        if code[mi] == '0':
                            changed = dict(fixed_features); changed[modality] = fixed_features[modality] + 37.
                            check(torch.equal(model(changed, mask), model(fixed_features, mask)), 'Absent modality influences prediction')
                prefix = f'{method}_{sample_hash[:12]}_{code}'
                path = write_npz('07_analysis/interpretability/' + prefix + '.npz', cxr_gradcam=cam,
                    ecg_integrated_gradients=ecg_ig, labs_group_shap=labs_phi, mask=np.array([c == '1' for c in code]))
                plots = plot_case('08_figures/u14/' + prefix, raw['cxr'].cpu().numpy()[0], cam, ecg_ig, labs_phi, names, code)
                record = {'sample_id_hash': sample_hash, 'model': method, 'seed': SEEDS[0], 'mask': code,
                          'label': int(case.label), 'probability': float(expit(logit)), 'logit': logit,
                          'selection_categories': case.selection_categories, 'ig_convergence_delta': ig_delta,
                          'shap_expected_logit': shap_expected, 'shap_additivity_residual': shap_residual,
                          'attribution_path': str(path.relative_to(ROOT)).replace('\\', '/'),
                          'attribution_sha256': sha(path), 'cxr_available': code[0] == '1',
                          'ecg_available': code[1] == '1', 'labs_available': code[2] == '1'}
                records.append(record)
                for i, name in enumerate(names):
                    attrs.append({'sample_id_hash': sample_hash, 'model': method, 'mask': code, 'seed': SEEDS[0],
                                  'feature_index': i, 'feature_name': name, 'value_index': i, 'indicator_index': i + 50,
                                  'shap_logit': float(labs_phi[i]), 'available': code[2] == '1'})
                caption = (f"{method}, seed01, case {sample_hash[:12]}, mask {code}; label={int(case.label)}, "
                    f"p={expit(logit):.4f}. Fixed case: {case.selection_categories}. CXR positive logit GradCAM; "
                    'ECG zero-standardized-baseline IG (128 steps), all 12 leads and 10 seconds; Labs top10 absolute '
                    'group-SHAP are displayed, all50 saved. Missing panels are not applicable. Model association, not causality.')
                figure_records.append({'figure_id': prefix, 'png': plots[0], 'pdf': plots[1], 'caption': caption,
                                       'data': record['attribution_path'], 'sample_id_hash': sample_hash})
                print('STEP107_CASE', method, sample_hash[:12], code, flush=True)
    check(frozen_digest(encoders) == encoder_before and all(frozen_digest(models[m]) == model_before[m] for m in models),
          'Frozen parameters/buffers changed during interpretation')
    save_csv('07_analysis/interpretability/attribution_index.csv', pd.DataFrame(records))
    save_csv('07_analysis/interpretability/labs_group_shap.csv', pd.DataFrame(attrs))
    save_csv('07_analysis/interpretability/numerical_warnings.csv', pd.DataFrame(all_warnings,
             columns=['sample_id_hash', 'model', 'mask', 'warning']))
    write_json('07_analysis/interpretability/figure_manifest.json', {'figures': figure_records})
    verify_lock()
    write_json('07_analysis/interpretability/acceptance.json', {'status': 'PASS', 'step': 107,
        'subtask': 'interpretation_errors_leave_one_out', 'case_count': len(cases), 'case_selection': selection_coverage,
        'interpretation_records': len(records), 'expected_records': len(cases) * 8, 'all7_proposed_masks_retained': True,
        'missing_attribution_zero_and_dependency_checked': True, 'source_bindings': source_bindings,
        'fixed_seed': SEEDS[0], 'no_model_updates': True, 'frozen_state_before_after_identical': True,
        'error_rows': error_rows, 'leave_one_out_rows': loo_rows, 'leave_one_out_models': MISSING_METHODS,
        'background_train_sample_hashes': train.loc[background_indices, 'sample_id_hash'].tolist(),
        'background_split': 'train', 'background_rows': 32, 'shap_samples': 512, 'shap_l1_reg': 0,
        'ig_steps': 128, 'warning_count': len(all_warnings), 'dependencies': dependency_receipt,
        'all_predictions_sha256': sha(prediction_path), 'plan_sha256': sha(ROOT / '05_configs/u14_plan.json'),
        'final_lock_sha256': LOCK_SHA, 'claim_scope': 'fixed-case model-conditional association; no clinical causal claims'})
    print('STEP107_INTERPRETATION_PASS', len(records), flush=True)


if __name__ == '__main__': main()
