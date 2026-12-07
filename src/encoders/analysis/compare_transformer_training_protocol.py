"""Summarize the locked, training-only Transformer comparison; never access test data."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / '05_configs/transformer_training_protocol_v1_plan.json'
RUNS = ROOT / '06_runs/complete_runs/transformer_training_protocol_v1'
AUDIT = ROOT / '01_inventory/u10/transformer_training_protocol_v1'
PROTOCOLS = ('adam_bce', 'adam_ap', 'adamw_ap')
SEEDS = (20260904, 20260905, 20260906, 20260907, 20260908)
METRICS = ('AUPRC', 'Brier', 'AUROC', 'Sensitivity', 'loss')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Nonfinite numeric result')
    return result


def slope(x, y):
    if len(x) < 2:
        return None
    center = statistics.mean(x)
    denominator = sum((v - center) ** 2 for v in x)
    if denominator == 0:
        return None
    return sum((a - center) * (b - statistics.mean(y)) for a, b in zip(x, y)) / denominator


def overfit(history, best_epoch):
    """Descriptive only: endpoint changes and OLS on epochs >= best_epoch."""
    epochs = [int(r['epoch']) for r in history]
    if not epochs or epochs != sorted(set(epochs)) or best_epoch not in epochs:
        raise ValueError('Missing/duplicated/nonmonotonic history or best epoch')
    segment = [r for r in history if int(r['epoch']) >= best_epoch]
    x = [int(r['epoch']) for r in segment]
    train = [finite(r['train_loss']) for r in segment]
    ap = [finite(r['validation']['AUPRC']) for r in segment]
    bce = [finite(r['validation']['loss']) for r in segment]
    dt, da, db = train[-1] - train[0], ap[-1] - ap[0], bce[-1] - bce[0]
    st, sa, sb = slope(x, train), slope(x, ap), slope(x, bce)
    enough = len(segment) >= 2
    return {
        'last_epoch': epochs[-1], 'post_best_points_including_best': len(segment),
        'train_loss_best_epoch': train[0], 'train_loss_last_epoch': train[-1],
        'validation_AUPRC_last_epoch': ap[-1], 'validation_BCE_last_epoch': bce[-1],
        'train_loss_delta_best_to_last': dt, 'validation_AUPRC_delta_best_to_last': da,
        'validation_BCE_delta_best_to_last': db,
        'train_loss_OLS_slope': st, 'validation_AUPRC_OLS_slope': sa,
        'validation_BCE_OLS_slope': sb,
        'endpoint_overfit': (dt < 0 and (da < 0 or db > 0)) if enough else None,
        'OLS_trend_overfit': (st < 0 and (sa < 0 or sb > 0)) if enough else None,
    }


def load_run(folder, family, number, plan, plan_sha, *, new_run):
    manifest_path, metrics_path = folder / 'run_manifest.json', folder / 'metrics.json'
    history_path = folder / 'history.json'
    manifest, metrics, history = read_json(manifest_path), read_json(metrics_path), read_json(history_path)
    label = f'seed{number:02d}'
    if manifest['status'] != 'COMPLETE' or manifest['seed'] != SEEDS[number - 1]:
        raise ValueError(f'Incomplete run or wrong seed: {folder}')
    if manifest['cohort_sha256'] != plan['cohort_sha256']:
        raise ValueError(f'Cohort mismatch: {folder}')
    if metrics.get('test_evaluated') is not False:
        raise ValueError(f'Expected train/validation-only metrics: {folder}')
    if manifest.get('test_evaluations', 0) != 0:
        raise ValueError(f'Test access recorded: {folder}')
    if new_run:
        if manifest.get('plan_sha256') != plan_sha or manifest.get('run_id') != folder.name:
            raise ValueError(f'Wrong locked plan/run identity: {folder}')
        config_path = folder / 'config.json'
        config = read_json(config_path)
        if digest(config_path) != manifest['configuration_sha256']:
            raise ValueError(f'Configuration hash mismatch: {folder}')
        if config['seed'] != SEEDS[number - 1] or config.get('seed_label') != label:
            raise ValueError(f'Configuration seed mismatch: {folder}')
    # Only read/hash the named train/validation artifacts, never all manifest artifacts.
    for path in (metrics_path, history_path):
        expected = manifest.get('artifacts', {}).get(path.name)
        if expected is not None and digest(path) != expected:
            raise ValueError(f'Train/validation artifact hash mismatch: {path}')
    validation = metrics['validation']
    if validation['n'] != 418 or validation['positives'] != 53 or validation['threshold'] != 0.5:
        raise ValueError(f'Validation population or threshold changed: {folder}')
    best = int(metrics['best_epoch'])
    best_rows = [r for r in history if int(r['epoch']) == best]
    if len(best_rows) != 1 or best_rows[0]['validation']['AUPRC'] != validation['AUPRC']:
        raise ValueError(f'Best checkpoint/history AUPRC mismatch: {folder}')
    if finite(validation['AUPRC']) != max(finite(r['validation']['AUPRC']) for r in history):
        raise ValueError(f'Checkpoint not selected by maximum validation AUPRC: {folder}')
    row = {'family': family, 'seed_label': label, 'seed': SEEDS[number - 1],
           'run_dir': str(folder), 'best_epoch': best, 'epochs': len(history),
           **{'validation_' + k: finite(validation[k]) for k in METRICS},
           'validation_n': validation['n'], 'validation_positives': validation['positives'],
           **overfit(history, best), 'run_manifest_sha256': digest(manifest_path),
           'metrics_sha256': digest(metrics_path), 'history_sha256': digest(history_path)}
    return row


def summarize(rows, family):
    selected = [r for r in rows if r['family'] == family]
    if [r['seed'] for r in selected] != list(SEEDS):
        raise ValueError(f'Exactly the five fixed seeds are required: {family}')
    result = {'n_seeds': len(selected)}
    for metric in METRICS:
        values = [r['validation_' + metric] for r in selected]
        result['validation_' + metric] = {'mean': statistics.mean(values),
                                          'sample_SD': statistics.stdev(values)}
    for flag in ('endpoint_overfit', 'OLS_trend_overfit'):
        result[flag + '_seeds'] = [r['seed_label'] for r in selected if r[flag] is True]
        result[flag + '_unassessable_seeds'] = [r['seed_label'] for r in selected if r[flag] is None]
    return result


def main(plan_sha):
    if digest(PLAN) != plan_sha:
        raise ValueError('Plan hash mismatch')
    plan = read_json(PLAN)
    if plan['seeds'] != list(SEEDS):
        raise ValueError('The five fixed numeric seeds changed')
    source_rel = Path(__file__).resolve().relative_to(ROOT).as_posix()
    expected_source = plan.get('source_hashes', {}).get(source_rel)
    if expected_source is not None and digest(__file__) != expected_source:
        raise ValueError('Analysis code hash differs from the locked plan')
    outputs = [AUDIT / n for n in ('per_seed_results.csv', 'training_protocol_summary.json', 'training_protocol_report.md')]
    if any(p.exists() for p in outputs):
        raise FileExistsError('Never overwrite an existing result report')
    rows = []
    # No partial summaries or selective omission: all 15 new runs must pass first.
    for family in PROTOCOLS:
        for number in range(1, 6):
            rows.append(load_run(RUNS / f'{family}_seed{number:02d}', family, number,
                                 plan, plan_sha, new_run=True))
    for family in ('fair_postln1', 'labs_g3'):
        for number in range(1, 6):
            label = f'seed{number:02d}'
            relative = (f'06_runs/complete_runs/transformer_revision_v1/complete_transformer_postln1_{label}'
                        if family == 'fair_postln1' else f'06_runs/labs_{label}_g3_focal')
            rows.append(load_run(ROOT / relative, family, number, plan, plan_sha, new_run=False))
    summary = {f: summarize(rows, f) for f in (*PROTOCOLS, 'fair_postln1', 'labs_g3')}
    # Exact mean-AUPRC ties alone are resolved by lower mean Brier; no extra cutoff.
    ordered = sorted(PROTOCOLS, key=lambda f: (-summary[f]['validation_AUPRC']['mean'],
                                              summary[f]['validation_Brier']['mean'], f))
    chosen = ordered[0]
    reference, selected = summary['fair_postln1'], summary[chosen]
    differences = {}
    for family in PROTOCOLS:
        current = summary[family]
        differences[family] = {
            'mean_AUPRC_minus_fair_postln1': current['validation_AUPRC']['mean'] - reference['validation_AUPRC']['mean'],
            'mean_AUPRC_minus_Labs': current['validation_AUPRC']['mean'] - summary['labs_g3']['validation_AUPRC']['mean'],
            'AUPRC_sample_SD_minus_fair_postln1': current['validation_AUPRC']['sample_SD'] - reference['validation_AUPRC']['sample_SD'],
            'mean_Brier_minus_fair_postln1': current['validation_Brier']['mean'] - reference['validation_Brier']['mean'],
            'mean_AUPRC_minus_new_adam_bce_control': current['validation_AUPRC']['mean'] - summary['adam_bce']['validation_AUPRC']['mean'],
        }
    delta = differences[chosen]
    answers = {
        'Q1_mean_AUPRC_higher_than_fair_frozen_Transformer': delta['mean_AUPRC_minus_fair_postln1'] > 0,
        'Q2_mean_AUPRC_higher_than_Labs': delta['mean_AUPRC_minus_Labs'] > 0,
        'Q3_AUPRC_sample_SD_lower_than_fair_frozen_Transformer': delta['AUPRC_sample_SD_minus_fair_postln1'] < 0,
        'Q4_endpoint_overfit_still_present': bool(selected['endpoint_overfit_seeds']),
        'Q4_OLS_trend_overfit_still_present': bool(selected['OLS_trend_overfit_seeds']),
    }
    result = {'status': 'COMPLETE', 'plan_sha256': plan_sha, 'analysis_source_sha256': digest(__file__),
              'fixed_seeds': list(SEEDS), 'test_access': False, 'new_runs': 15,
              'selection_rule': 'Five-seed mean validation AUPRC descending; only exact AP ties use mean Brier ascending. An exact AP+Brier tie uses recipe name.',
              'ranked_protocols': ordered, 'selected_protocol': chosen, 'summary': summary,
              'differences': differences, 'answers': answers, 'rows': rows,
              'overfit_definition': 'Best-checkpoint epoch through final epoch, inclusive: endpoint train-loss delta < 0 and (validation AP delta < 0 or validation BCE delta > 0); separately, OLS slopes with the same sign rule. Fewer than two epochs is unassessable. Descriptive only; never used for selection.',
              'scope': 'Validation-only comparison on repeatedly used patients; sample SD is across five seeds, not a patient-level uncertainty interval. No significance, Concat-superiority, calibration or test-performance claim.',
              'search_closed': True, 'additional_configs_or_structure_search_authorized': False}
    lines = ['# Complete Transformer 固定结构训练方式对照', '',
             '固定1层Post-LN、三模态各1个token、CLS输出，编码器冻结；仅比较预先锁定的三种训练方式。',
             '以下仅为train/validation结果；未读取测试集。本轮15个新运行全部完成后统一汇总，不选择最好seed。', '',
             '## 五种子结果（mean ± sample SD）', '',
             '| 配置 | Validation AUPRC | Brier | 端点过拟合seed数 | OLS趋势过拟合seed数 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for family, value in summary.items():
        ap, br = value['validation_AUPRC'], value['validation_Brier']
        lines.append(f"| {family} | {ap['mean']:.6f} ± {ap['sample_SD']:.6f} | {br['mean']:.6f} ± {br['sample_SD']:.6f} | {len(value['endpoint_overfit_seeds'])}/5 | {len(value['OLS_trend_overfit_seeds'])}/5 |")
    yn = lambda value: '是' if value else '否'
    lines += ['', '## 选择与四个问题', '',
              f'按五种子平均validation AUPRC选定：{chosen}。只有AUPRC均值完全相等时才用Brier排序；未设置Brier数值门槛。', '',
              f"1. 相比原公平冻结Transformer，平均AUPRC更高：{yn(answers['Q1_mean_AUPRC_higher_than_fair_frozen_Transformer'])}；差值 {delta['mean_AUPRC_minus_fair_postln1']:+.6f}。",
              f"2. 平均AUPRC仍高于Labs：{yn(answers['Q2_mean_AUPRC_higher_than_Labs'])}；差值 {delta['mean_AUPRC_minus_Labs']:+.6f}。",
              f"3. AUPRC种子间sample SD更低：{yn(answers['Q3_AUPRC_sample_SD_lower_than_fair_frozen_Transformer'])}；SD差值 {delta['AUPRC_sample_SD_minus_fair_postln1']:+.6f}。",
              f"4. 仍有过拟合迹象：端点定义 {yn(answers['Q4_endpoint_overfit_still_present'])}（{', '.join(selected['endpoint_overfit_seeds']) or '无'}）；OLS趋势定义 {yn(answers['Q4_OLS_trend_overfit_still_present'])}（{', '.join(selected['OLS_trend_overfit_seeds']) or '无'}）。", '',
              '## 过拟合定义与解释范围', '',
              '端点规则：从best checkpoint所在epoch到最后epoch，训练loss下降，并且validation AUPRC下降或validation BCE上升。OLS规则：在同一区间（含best epoch）分别拟合三条直线，训练loss斜率<0，同时AUPRC斜率<0或BCE斜率>0。原始差值和斜率全部保留在CSV/JSON；不足两点标记为不可判断。',
              '“OLS下降趋势”不代表每个epoch严格单调下降；上述描述不参与选模，也不构成无过拟合保证。',
              'AUPRC排序与Brier复核分开呈现；Brier变差或波动未改善也如实保留，不据此追加实验。种子标准差不是患者置信区间，不能据此宣称统计显著或独立测试集改善。',
              '原公平对照、当前重新运行的Adam/BCE对照均保留；每种方案相对两者的差值见JSON。未以超过Concat为目标。',
              '本轮固定搜索到此结束，无论正负结果均不追加配置或增加结构复杂度。', '',
              '## 追溯', '', f'计划SHA256：{plan_sha}', f'汇总代码SHA256：{digest(__file__)}',
              'per_seed_results.csv：15个新运行、5个原公平对照、5个Labs，共25行；包含绝对运行路径及来源文件SHA256。',
              'training_protocol_summary.json：排序、五种子均值/样本标准差、差值、四个问题和完整逐seed数据。', '']
    if digest(PLAN) != plan_sha:
        raise ValueError('Plan changed during analysis')
    AUDIT.mkdir(parents=True, exist_ok=True)
    with outputs[0].open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with outputs[1].open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    with outputs[2].open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines))
    print(json.dumps({'status': result['status'], 'selected_protocol': chosen,
                      'answers': answers, 'outputs': [str(p) for p in outputs]}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-sha', required=True)
    main(parser.parse_args().plan_sha)
