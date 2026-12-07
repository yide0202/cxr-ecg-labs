"""Numeric reporting for the predeclared retry only; no model selection from test."""
import argparse,json,time
import numpy as np
import pandas as pd
import yaml
from src.data.features_checks import ROOT
from src.evaluation.evaluator import binary_metrics
from src.training.ecg_filter_loader import digest
from src.training.retry_unimodal import PLAN,INVENTORY,read_plan,check_hashes,write_once

def summarize(plan_sha):
    plan=read_plan(plan_sha)
    check_hashes(plan['preservation_hashes'])
    new_ids={r['run_id'] for r in plan['runs']}
    entries=[('cxr','cxr_seed01_noaug'),('labs','labs_seed01_weight1'),('labs','labs_seed01_focal')]
    entries += [(e['modality'],e['run_id']) for e in plan['runs']]
    rows=[];input_hashes={}
    for modality,run_id in entries:
        run=ROOT/'06_runs'/run_id
        manifest=json.loads((run/'run_manifest.json').read_text(encoding='utf-8'))
        if manifest['status']!='COMPLETE':
            raise RuntimeError('Trial incomplete: '+run_id)
        if run_id in new_ids and manifest['plan_sha256']!=plan_sha:
            raise ValueError('Trial plan mismatch')
        config=yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8'))
        predictions=pd.read_parquet(run/'predictions.parquet')
        if set(predictions.split)!={'validation'} or len(predictions)!=418 or predictions.sample_id_hash.duplicated().any():
            raise ValueError('Validation coverage mismatch')
        saved=json.loads((run/'metrics.json').read_text(encoding='utf-8'))['validation']
        metrics=binary_metrics(predictions.label.to_numpy(),predictions.probability.to_numpy())
        for k in ['AUROC','AUPRC','Brier','Sensitivity','Specificity','F1']:
            if abs(saved[k]-metrics[k])>1e-12:
                raise ValueError('Metric discrepancy: '+run_id+'/'+k)
        if int(predictions.label.sum())!=53:
            raise ValueError('Validation labels changed')
        for name,sha in manifest['artifacts'].items():
            if name in ['best.ckpt','history.json','predictions.parquet','metrics.json'] and digest(run/name)!=sha:
                raise ValueError('Manifest artifact mismatch: '+run_id+'/'+name)
        history=json.loads((run/'history.json').read_text())
        if run_id in new_ids:
            for h in history:
                if h['train_samples']!=5419 or not np.isfinite([h['train_loss'],h['max_preclip_grad_norm']]).all():
                    raise ValueError('Invalid epoch')
        mean_p=float(predictions.probability.mean())
        row=dict(modality=modality,run_id=run_id,kind='new_retry' if run_id in new_ids else 'historical_reference',
            seed=config['seed'],status=manifest['status'],epochs=len(history),best_epoch=manifest['best_epoch'],
            validation_AUPRC=metrics['AUPRC'],validation_Brier=metrics['Brier'],validation_AUROC=metrics['AUROC'],
            validation_Sensitivity=metrics['Sensitivity'],validation_Specificity=metrics['Specificity'],
            validation_F1=metrics['F1'],validation_loss=saved['loss'],validation_n=metrics['n'],
            validation_prevalence=metrics['prevalence'],validation_mean_probability=mean_p,
            calibration_in_large_gap=mean_p-metrics['prevalence'],
            relative_AUPRC_above_prevalence=metrics['AUPRC']/metrics['prevalence']-1,
            training_learning_rate=config['learning_rate'],
            finetune_learning_rate=config.get('finetune_learning_rate',config['learning_rate']) if modality=='cxr' else None,
            freeze_epochs=config.get('freeze_epochs'),loss=config.get('loss','weighted_bce'),
            last_epoch_validation_loss=history[-1]['validation']['loss'],
            best_checkpoint_before_or_at_thaw=bool(modality=='cxr' and manifest['best_epoch']<=config['freeze_epochs']),
            test_evaluations_this_trial=manifest['test_evaluations'] if run_id in new_ids else None,
            historical_test_scope='Not read in this report; earlier test exposure is disclosed in plan',
            run_directory='06_runs/'+run_id,configuration_sha256=digest(run/'config.yaml'),
            mean_probability_is_raw_sigmoid=True)
        rows.append(row)
        for name in ['run_manifest.json','config.yaml','history.json','metrics.json','predictions.parquet']:
            input_hashes[str((run/name).relative_to(ROOT)).replace('\\','/')]=digest(run/name)
    frame=pd.DataFrame(rows)
    for modality,ref in [('cxr','cxr_seed01_noaug'),('labs','labs_seed01_weight1')]:
        refrow=frame.loc[frame.run_id.eq(ref)].iloc[0]
        mask=frame.modality.eq(modality)
        frame.loc[mask,'delta_AUPRC_vs_reference']=frame.loc[mask,'validation_AUPRC']-refrow.validation_AUPRC
        frame.loc[mask,'relative_AUPRC_vs_reference']=frame.loc[mask,'validation_AUPRC']/refrow.validation_AUPRC-1
        frame.loc[mask,'delta_Brier_vs_reference']=frame.loc[mask,'validation_Brier']-refrow.validation_Brier
    out=ROOT/'09_tables/retry_20260907'
    for modality in ['cxr','labs']:
        part=frame.loc[frame.modality.eq(modality)].sort_values(['validation_AUPRC','validation_Brier'],ascending=[False,True])
        write_once(out/f'{modality}_model_selection.csv',part.to_csv(index=False,na_rep=''))
    write_once(out/'run_index.csv',frame.loc[frame.run_id.isin(new_ids)].to_csv(index=False,na_rep=''))
    original=pd.read_parquet(ROOT/'06_runs/labs_seed01_focal/predictions.parquet').set_index('sample_id_hash')
    retry=pd.read_parquet(ROOT/'06_runs/labs_seed01_retry_focal/predictions.parquet').set_index('sample_id_hash').loc[original.index]
    replay_diff=float(np.max(np.abs(original.probability.to_numpy()-retry.probability.to_numpy())))
    ranked=frame.loc[frame.modality.eq('cxr')].sort_values(['validation_AUPRC','validation_Brier'],ascending=[False,True])
    best=ranked.iloc[0]
    lines=['# U09 Labs与CXR补充试验记录','',
      '范围：按用户要求运行3个新试验，均为原seed01（20260904）。Labs复现Focal配置，CXR比较解冻后学习率和冻结时长。不是新的5种子实验，不自动替换原锁定配置。',
      '',
      '| 运行 | 验证AUPRC | Brier↓ | 敏感度 | 平均预测死亡率 | 最佳轮/总轮 |',
      '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['run_id']} | {r['validation_AUPRC']:.6f} | {r['validation_Brier']:.6f} | {r['validation_Sensitivity']:.2%} | {r['validation_mean_probability']:.2%} | {r['best_epoch']}/{r['epochs']} |")
    lines += ['', '验证集：418次住院，53次死亡，实际死亡率12.6794%。所有概率均为未校准、未重缩放的原始sigmoid输出；阈值固定0.5。','',
      '## 怎么执行','',
      '1. Labs：直接调用原SHA锁定RTDL MLP与torchvision.ops.sigmoid_focal_loss，alpha=0.905148551393246、gamma=2，其他超参数及原seed均不变，从头训练。没有把原预测复制为新训练结果。',
      '2. CXR学习率试验：保留224、无增强、冻结2轮和原训练配置；只在第3轮解冻时将学习率2.951e-5改为1e-5。之后仍用原官方ReduceLROnPlateau调度器。',
      '3. CXR冻结期试验：仅将冻结期由2轮改为5轮，学习率不变；最少训练轮数由7改为10，保证仍有至少5轮全量微调。没有增加额外优化因素。',
      '4. 三个运行都复用原Trainer、evaluator和Dataset，按验证AUPRC保存best.ckpt；保存完整history、验证逐住院概率和真实运行manifest。没有调用test加载器。',
      '',
      '## 结果与限制','',
      f'Labs新旧Focal预测按样本键对齐后，最大概率绝对差为{replay_diff:.12g}。同一种子的重新训练属于复现，不增加独立种子数。',
      f'本轮CXR候选及原配置中，按验证AUPRC排序第一为{best.run_id}（{best.validation_AUPRC:.6f}）。这只是单种子验证比较，不是五种子稳定性结论；原锁定模型未被覆盖。',
      'Labs必须同时查看AUPRC、Brier和平均预测概率，不能把敏感度提高写成概率已经可靠。训练Focal损失与评价普通BCE损失不是同一个量，不直接比较其绝对数值。',
      'G3仍未修复：279项Labs值在预测时点之后才可用，涉及54次住院。用户暂缓修复；本报告不宣称无时间泄漏或G1–G5全部通过。',
      '旧测试结果此前已经查看过，本轮为事后提出的补充试验；本轮未分析测试预测或指标，未创建test加载器、未进行测试评价或测试调参。旧测试预测文件仅用于保护哈希核对。','',
      '## 小问题与处理','',
      '启动前早期环境台账的requirements.lock哈希过时，第一次初始化因此停止。核对发现锁文件在9月6日已更新；当前Python、torch和已记录核心包版本与上一轮已完成训练一致。本轮未安装依赖、未重建环境，实际锁哈希已写入本轮计划。',
      '新增学习率/冻结期逻辑及复用组件初次针对性测试：33 passed。随后补充真实样本键的回归测试，4项新增逻辑测试全部通过。',
      'Labs训练完成后，新增验收代码错误地把sample_id_hash当作cohort的现成列，触发KeyError并停止后续运行。已改为使用Dataset原有sample_hash(sample_id)逐键核对，保留原错误manifest和原训练快照；原计划不覆盖，修订另存plan_r1.json。Labs仅重载best.ckpt完成验收，没有重新优化或改写best/last检查点及训练历史。此后CXR使用修正后的验收代码。',
      '训练期间的AMP跳步及数值检查以各运行manifest为准，不把AMP自动跳步隐瞒为0。',
      '', '原数据、缓存、旧源码、原15个运行、原模型选择表和Excel/Word均按预存哈希检查，未覆盖。新输出单独位于09_tables/retry_20260907及三个新06_runs目录。','',
      '来源：',
      '- [官方RTDL MLP](https://github.com/yandex-research/rtdl-revisiting-models/blob/e3ed46cac38568785289d8fa16b8cfa585bde27e/package/rtdl_revisiting_models.py)',
      '- [官方torchvision Focal Loss](https://github.com/pytorch/vision/blob/7a9db90e9aadea3e3e1fec35969601167e9efd4f/torchvision/ops/focal_loss.py)',
      '- 本轮原计划：05_configs/u09_retry_20260907_plan.json；验收代码修订：05_configs/u09_retry_20260907_plan_r1.json。新训练行为只是调用官方组件的连接代码，不是论文方法复现宣称。']
    write_once(INVENTORY/'retry_report.md','\n'.join(lines)+'\n')
    report=dict(plan_sha256=plan_sha,execution_status='COMPLETE',runs=rows,
        maximum_focal_replay_probability_difference=replay_diff,
        cxr_top_single_seed_validation_candidate=best.run_id,
        old_artifacts_preserved=True,test_evaluations_this_trial=0,
        G3='UNRESOLVED',official_config_replaced=False,new_independent_seed_count=0,
        audited_inputs=input_hashes,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write_once(INVENTORY/'retry_results.json',json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
    print(frame[['run_id','validation_AUPRC','validation_Brier','validation_Sensitivity','validation_mean_probability','best_epoch']].to_json(orient='records'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan-sha',required=True)
    summarize(p.parse_args().plan_sha)
