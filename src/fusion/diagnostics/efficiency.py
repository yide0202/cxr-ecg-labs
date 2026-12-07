"""Step107 fixed-seed GPU efficiency, after Step106 PASS; no training or tuning.

Official fvcore operation estimates are explicitly partial when unsupported ops
occur. Actual latency is measured independently and includes the existing checks.
"""
from pathlib import Path
import sys, os, json, time, warnings
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from interpretation import (ROOT, MAIN, LOCK_SHA, SEEDS, METHODS, COMBINATIONS, MODALITIES, DIMS,
                            SOURCE, ZERO, check, read, sha, step_pass, verify_lock, target,
                            save_csv, write_json, dependencies, load_fixed_model,
                            frozen_digest, mask_tensor)
import numpy as np
import pandas as pd
import torch
from torch import nn


class FeatureAdapter(nn.Module):
    def __init__(self, model, code):
        super().__init__(); self.model, self.code = model, code
    def forward(self, cxr, ecg, labs):
        return self.model({'cxr': cxr, 'ecg': ecg, 'labs': labs}, mask_tensor(self.code, len(cxr), cxr.device))


class RawAdapter(nn.Module):
    """Evaluate only available encoders. Missing features are input-free zeros."""
    def __init__(self, model, encoders, code):
        super().__init__(); self.model, self.encoders, self.code = model, encoders, code
    def forward(self, cxr, ecg, labs):
        raw = {'cxr': cxr, 'ecg': ecg, 'labs': labs}
        features = {m: self.encoders[m](raw[m]) if self.code[i] == '1'
                    else raw[m].new_zeros((len(cxr), DIMS[m])) for i, m in enumerate(MODALITIES)}
        return self.model(features, mask_tensor(self.code, len(cxr), cxr.device))


def latency(model, args, warmup, repeats):
    """Synchronized wall-time includes Python checks; excludes transfer and loading."""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup): model(*args)
        torch.cuda.synchronize()
        durations, peak_values = [], []
        baseline_bytes = int(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        for _ in range(repeats):
            torch.cuda.synchronize(); begin = time.perf_counter()
            value = model(*args)
            torch.cuda.synchronize(); durations.append((time.perf_counter() - begin) * 1000.)
            check(value.shape == (len(args[0]),) and torch.isfinite(value).all().item(),
                  'Efficiency forward output invalid')
        peak_values.append(int(torch.cuda.max_memory_allocated()))
    return {'latency_median_ms': float(np.median(durations)), 'latency_p95_ms': float(np.percentile(durations, 95)),
            'latency_min_ms': float(np.min(durations)), 'latency_max_ms': float(np.max(durations)),
            'throughput_samples_per_second': float(len(args[0]) * 1000 / np.median(durations)),
            'cuda_peak_allocated_bytes': max(peak_values),
            'cuda_baseline_allocated_bytes': baseline_bytes,
            'cuda_peak_increment_bytes': max(0, max(peak_values) - baseline_bytes),
            'cuda_memory_scope': 'whole-process absolute baseline/peak; increment above resident models and inputs',
            'timed_repeats': repeats,
            'warmup': warmup, 'timings_ms': durations}


def torch_operations(model, args):
    """Official 2*MAC count with fused inference kernels expanded for counting only.

    Timing never uses this backend context. No weights or architecture are changed.
    This counter intentionally does not claim all elementwise-operation FLOPs.
    """
    from torch.utils.flop_counter import FlopCounterMode
    prior_fastpath = torch.backends.mha.get_fastpath_enabled()
    prior_cudnn = torch.backends.cudnn.enabled
    with torch.no_grad():
        reference = model(*args).detach()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=False):
            with FlopCounterMode(display=False) as counter:
                expanded = model(*args).detach()
    finally:
        torch.backends.mha.set_fastpath_enabled(prior_fastpath)
    check(torch.backends.mha.get_fastpath_enabled() == prior_fastpath
          and torch.backends.cudnn.enabled == prior_cudnn, 'Profiling backend was not restored')
    check(reference.shape == expanded.shape and torch.isfinite(expanded).all().item(),
          'Expanded profiling forward shape/numeric failure')
    difference = float((reference - expanded).abs().max().item())
    check(torch.allclose(reference, expanded, atol=2e-4, rtol=2e-4),
          'Expanded profiling backend differs from original inference beyond fixed tolerance')
    by_module = {name: {str(operator): int(value) for operator, value in counts.items()}
                 for name, counts in counter.get_flop_counts().items()}
    by_operator = by_module.get('Global', {})
    total = int(counter.get_total_flops())
    check(np.isfinite(total) and total > 0, 'Official torch operation count invalid')
    coverage = {}
    for name, module in model.named_modules():
        if not isinstance(module, (nn.MultiheadAttention, nn.LSTM)):
            continue
        full_name = type(model).__name__ + ('.' + name if name else '')
        counts = by_module.get(full_name, {})
        if isinstance(module, nn.MultiheadAttention):
            covered = any(('attention' in op or op in ('aten.bmm', 'aten.matmul')) and value > 0
                          for op, value in counts.items())
        else:
            covered = any(op in ('aten.mm', 'aten.addmm', 'aten.bmm') and value > 0
                          for op, value in counts.items())
        coverage[full_name] = {'module_type': type(module).__name__,
                               'major_matrix_operations_covered': covered, 'by_operator': counts}
        check(covered, 'Official counter omitted major attention/LSTM operations: ' + full_name)
    return {'torch_supported_2x_MAC_FLOPs': total, 'torch_by_operator': by_operator,
            'torch_by_module': by_module, 'torch_major_operation_coverage': coverage,
            'torch_flop_status': 'SUPPORTED_MATRIX_OP_ESTIMATE',
            'torch_flop_convention': 'official torch FlopCounterMode: multiply+add=2; not all elementwise ops counted',
            'profiling_forward_max_abs_error': difference,
            'profiling_forward_atol': 2e-4, 'profiling_forward_rtol': 2e-4,
            'profiling_forward_matches_original': True, 'profiling_backend_restored': True}


def operations(model, args):
    from fvcore.nn import FlopCountAnalysis
    # No custom FLOP formula is introduced. Report exactly official supported ops.
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            with torch.no_grad():
                counter = FlopCountAnalysis(model, args)
                counter.unsupported_ops_warnings(False).uncalled_modules_warnings(False).tracer_warnings('none')
                by_operator = dict(counter.by_operator())
                total = float(counter.total())
                unsupported = {name: int(count) for name, count in counter.unsupported_ops().items()}
                uncalled = sorted(counter.uncalled_modules())
        mac_operators = {'conv', 'linear', 'addmm', 'matmul', 'mm', 'bmm', 'einsum'}
        macs = float(sum(value for key, value in by_operator.items() if key in mac_operators))
        others = float(total - macs)
        result = {'fvcore_operation_count': total, 'supported_MAC_count': macs,
                'supported_non_MAC_operation_count': others, 'approx_2x_MAC_FLOPs': 2. * macs + others,
                'flop_status': 'PARTIAL_UNSUPPORTED' if unsupported else 'SUPPORTED_OP_ESTIMATE',
                'unsupported_operators': unsupported, 'by_operator': by_operator,
                'uncalled_modules': uncalled, 'trace_warnings': [str(w.message) for w in captured],
                'trace_error': None, 'flop_convention': 'fvcore FMA=1; approximate FLOPs=2*MAC+other supported operations'}
    except Exception as exc:
        # Instrumentation limitation is not silently interpreted as zero FLOPs.
        result = {'fvcore_operation_count': None, 'supported_MAC_count': None,
                'supported_non_MAC_operation_count': None, 'approx_2x_MAC_FLOPs': None,
                'flop_status': 'TRACE_UNSUPPORTED', 'unsupported_operators': {}, 'by_operator': {},
                'uncalled_modules': [], 'trace_warnings': [], 'trace_error': repr(exc),
                'flop_convention': 'Official fvcore could not trace this fixed inference route; count unavailable'}
    # Keep fvcore diagnostics unchanged; do not add the two counters (double counting).
    result.update(torch_operations(model, args))
    return result


def count_encoder(encoders, code):
    by_modality = {m: sum(p.numel() for name, p in encoders[m].named_parameters()
                         if not name.startswith('output_head.')) for m in MODALITIES}
    active = sum(by_modality[m] for i, m in enumerate(MODALITIES) if code[i] == '1')
    return by_modality, int(active)


def main():
    step_pass(106); verify_lock(); dep = dependencies()
    plan = read(ROOT / '05_configs/u14_plan.json'); cfg = plan['efficiency']
    check(plan['formal_final_lock_sha256'] == LOCK_SHA and cfg['seed'] == SEEDS[0], 'Wrong efficiency lock/seed')
    check(cfg['batch_sizes'] == [1, 16] and cfg['warmup'] == 20 and cfg['timed_repeats'] == 100,
          'Fixed efficiency budget changed')
    check(not (ROOT / '07_analysis/efficiency.csv').exists(), 'Efficiency results already exist')
    check(torch.cuda.is_available(), 'Locked existing-CUDA-GPU efficiency target unavailable')
    from encoders import build_encoders, sources_for
    from cache_integrity import raw_cache, feature_file
    from feature_cache import feature_paths
    from runtime import seed_all
    seed_all(SEEDS[0]); device = 'cuda'; raw_cache('train')
    cohort = pd.read_parquet(ROOT / '03_processed/train/cohort.parquet')
    positions = cohort.sort_values('sample_id_hash', kind='stable').index[:16].to_numpy()
    raw_numpy = {m: np.load(ROOT / f'03_processed/train/{m}.npy', mmap_mode='r', allow_pickle=False) for m in MODALITIES}
    paths = feature_paths('C2', SEEDS[0], 'train')
    for modality, path in paths.items(): feature_file(path, 'train', modality)
    feature_numpy = {m: np.load(ROOT / path, mmap_mode='r', allow_pickle=False) for m, path in paths.items()}
    raw_inputs = {m: torch.from_numpy(np.array(a[positions], copy=True)).to(device) for m, a in raw_numpy.items()}
    feature_inputs = {m: torch.from_numpy(np.array(a[positions], copy=True)).to(device) for m, a in feature_numpy.items()}
    encoders = build_encoders('C2', SEEDS[0]).to(device).eval().requires_grad_(False)
    encoder_before = frozen_digest(encoders)
    # A family row represents native/full111 input; all seven routed bank members
    # are also explicit rows (the family111 duplicate is clearly labelled).
    routes = [{'model': method, 'combination': SOURCE[method][1] if method in SOURCE else '111',
               'route_scope': 'method_family_native_input'} for method in METHODS]
    routes += [{'model': 'combination_specific', 'combination': code,
                'route_scope': 'combination_specific_route'} for code in COMBINATIONS]
    rows, details, bindings = [], [], {}
    for route in routes:
        method, code = route['model'], route['combination']
        model, binding = load_fixed_model(method, SEEDS[0], code, device=device, encoders=encoders)
        initial = frozen_digest(model); bindings[method + ':' + code] = binding
        by_modality, active = count_encoder(encoders, code)
        fusion_count = int(sum(p.numel() for p in model.parameters()))
        bank_count = None
        if method == 'combination_specific':
            from baselines_models import CombinationSpecific
            bank_count = sum(sum(p.numel() for p in CombinationSpecific(c).parameters()) for c in COMBINATIONS)
        wrappers = {'fusion_only': FeatureAdapter(model, code), 'raw_active_encoders_plus_fusion': RawAdapter(model, encoders, code)}
        for batch_size in cfg['batch_sizes']:
            raw = tuple(raw_inputs[m][:batch_size] for m in MODALITIES)
            cached = tuple(feature_inputs[m][:batch_size] for m in MODALITIES)
            with torch.no_grad():
                direct = wrappers['raw_active_encoders_plus_fusion'](*raw)
                reference = wrappers['fusion_only'](*cached)
                check(torch.allclose(direct, reference, atol=2e-4, rtol=2e-4), 'Efficiency raw/cache identity mismatch')
            for scope, wrapper in wrappers.items():
                args = cached if scope == 'fusion_only' else raw
                actual = latency(wrapper, args, cfg['warmup'], cfg['timed_repeats'])
                estimate = operations(wrapper, args)
                if frozen_digest(model) != initial or frozen_digest(encoders) != encoder_before:
                    raise RuntimeError('Frozen state changed during timing/profiling')
                row = {**route, 'seed': SEEDS[0], 'seed_label': 'seed01', 'batch_size': batch_size,
                       'scope': scope, 'device': torch.cuda.get_device_name(0), 'precision': 'float32',
                       'parameters': active + fusion_count, 'active_encoder_parameters': active,
                       'scope_parameters': fusion_count if scope == 'fusion_only' else active + fusion_count,
                       'parameters_definition': 'active deployed encoder plus fusion; scope_parameters matches timing scope',
                       'all3_encoder_parameters': sum(by_modality.values()), 'fusion_parameters': fusion_count,
                       'bank_fusion_parameters_7routes': bank_count, 'encoder_parameters_by_modality': json.dumps(by_modality),
                       'source_classifier_counted_only_for_single_modal': method in SOURCE,
                       'checkpoint_sha256': binding['sha256'], 'final_lock_sha256': LOCK_SHA,
                       'timing_includes_host_to_device_or_data_loading': False,
                       'timing_includes_original_model_input_checks': True,
                       **{key: value for key, value in actual.items() if key != 'timings_ms'},
                       **{key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                          for key, value in estimate.items()}}
                rows.append(row); details.append({**route, 'batch_size': batch_size, 'scope': scope,
                                                 'timings_ms': actual['timings_ms'], 'flop_details': estimate})
                print('STEP107_EFFICIENCY', method, code, batch_size, scope, estimate['flop_status'], flush=True)
        del wrappers, model; torch.cuda.empty_cache()
    check(len(rows) == 21 * 2 * 2, 'Efficiency method/route/batch/scope coverage incomplete')
    verify_lock()
    frame = pd.DataFrame(rows)
    check(np.isfinite(frame.torch_supported_2x_MAC_FLOPs).all()
          and frame.torch_supported_2x_MAC_FLOPs.gt(0).all(), 'Incomplete official operation-count coverage')
    check(frame.profiling_forward_matches_original.all() and frame.profiling_backend_restored.all(),
          'Profiling equivalence or backend restoration failed')
    save_csv('07_analysis/efficiency.csv', frame)
    write_json('07_analysis/interpretability/efficiency_raw_measurements.json', {'measurements': details})
    write_json('07_analysis/interpretability/efficiency_acceptance.json', {
        'status': 'PASS', 'step': 107, 'subtask': 'efficiency', 'rows': len(rows), 'method_families': METHODS,
        'explicit_combination_routes': COMBINATIONS, 'seed': SEEDS[0], 'batch_sizes': cfg['batch_sizes'],
        'warmup': cfg['warmup'], 'timed_repeats': cfg['timed_repeats'], 'sample_split': 'train',
        'sample_hashes': cohort.loc[positions, 'sample_id_hash'].tolist(), 'no_test_used_for_benchmark_input': True,
        'bindings': bindings, 'frozen_state_unchanged': True, 'dependencies': dep,
        'unsupported_trace_rows': int(frame.flop_status.eq('TRACE_UNSUPPORTED').sum()),
        'partial_operator_rows': int(frame.flop_status.eq('PARTIAL_UNSUPPORTED').sum()),
        'official_torch_count_rows': int(frame.torch_supported_2x_MAC_FLOPs.gt(0).sum()),
        'major_attention_lstm_operations_covered': True,
        'original_vs_expanded_forward_max_abs_error': float(frame.profiling_forward_max_abs_error.max()),
        'profiling_backends_restored': True, 'latency_uses_original_backend': True,
        'full_flop_claim': False, 'latency_is_actual_measurement': True,
        'environment': {'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
                        'gpu': torch.cuda.get_device_name(0), 'cudnn': torch.backends.cudnn.version()},
        'plan_sha256': sha(ROOT / '05_configs/u14_plan.json'), 'final_lock_sha256': LOCK_SHA})
    print('STEP107_EFFICIENCY_PASS', len(rows), flush=True)


if __name__ == '__main__': main()
