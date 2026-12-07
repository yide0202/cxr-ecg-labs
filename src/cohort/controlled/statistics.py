"""Reuse original patient-bootstrap metrics; descriptive supplemental evaluation."""
from common import *
import traceback
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from u14.statistics import weighted_metrics,patient_cluster_counts,METRICS
import runtime
runtime()
from evaluator import metrics as sklearn_metrics

MISSING=('zerofill_concat','zerofill_weighted','zerofill_transformer','proposed','proposed_no_consistency',
         'combination_specific','medfuse_style','drfuse_style')

def main():
    completed=read(HERE/'INFERENCE_COMPLETE.json')
    assert completed['status']=='COMPLETE' and completed['model_lock_sha256']==sha(HERE/'MODEL_LOCK.json')
    for name,digest in completed['prediction_files'].items(): assert sha(HERE/name)==digest,name
    c=pd.read_parquet(HERE/'data/cohort.parquet');y=c.hospital_expire_flag.to_numpy(dtype='int64')
    lock=read(HERE/'DATA_LOCK.json');assert sha(HERE/'data/cohort.parquet')==lock['data_files']['data/cohort.parquet']
    out=HERE/'results';out.mkdir(exist_ok=True)
    write('STATUS.json',dict(status='PATIENT_BOOTSTRAP_STATISTICS',replicates=2000,refitting=False))
    patients,inverse,counts,weights,rejected=patient_cluster_counts(y,c.subject_id.to_numpy(),replicates=2000,seed=20260908)
    np.savez(out/'patient_bootstrap.npz',patient_ids=patients,admission_patient_index=inverse,patient_counts=counts)
    tasks=pd.read_csv(HERE/'prediction_index.csv');assert len(tasks)==510
    groups=list(tasks.groupby(['method','condition'],sort=True))
    all_points={};all_boot={};per_seed=[];calibration=[]
    for groupnum,((method,condition),g) in enumerate(groups,1):
        g=g.sort_values('seed');assert g.seed.tolist()==SEEDS
        cache=out/f'bootstrap_cache/{method}__{condition}.npz';cache.parent.mkdir(exist_ok=True)
        points=[];boots=np.zeros((2000,len(METRICS)),float)
        if cache.exists():
            with np.load(cache) as z:
                assert str(z['model_lock_sha256'].item())==sha(HERE/'MODEL_LOCK.json')
                boots=np.array(z['bootstrap'],copy=True)
            cached=True
        else: cached=False
        for row in g.itertuples(index=False):
            with np.load(HERE/row.file) as z: logits=z[condition].astype('float64')
            p=expit(logits)
            point=weighted_metrics(y,p,np.ones(len(y)),logits=logits)[0]
            reference=sklearn_metrics(y,logits)
            for j,key in enumerate(METRICS):
                if key!='ECE': np.testing.assert_allclose(point[j],reference[key],rtol=1e-10,atol=1e-12)
            points.append(point)
            per_seed.append(dict(method=method,condition=condition,seed=row.seed,**dict(zip(METRICS,point)),
                                 **{k:reference[k] for k in ('TN','FP','FN','TP','n','positive','prevalence','mean_probability')}))
            bins=np.minimum((p*15).astype(int),14)
            for b in range(15):
                mask=bins==b;size=int(mask.sum())
                calibration.append(dict(method=method,condition=condition,seed=row.seed,bin=b,lower=b/15,upper=(b+1)/15,
                                        count=size,mean_probability=float(p[mask].mean()) if size else None,
                                        observed_mortality=float(y[mask].mean()) if size else None))
            if not cached:
                for start in range(0,2000,128):
                    boots[start:start+128]+=weighted_metrics(y,p,weights[start:start+128],logits=logits)/len(SEEDS)
        points=np.stack(points)
        if not cached: np.savez(cache,bootstrap=boots,model_lock_sha256=np.array(sha(HERE/'MODEL_LOCK.json')))
        all_points[(method,condition)]=points.mean(0);all_boot[(method,condition)]=boots
        if groupnum%5==0: log('bootstrap',completed_conditions=groupnum,total_conditions=len(groups))
    for method in MISSING:
        for view,codes in [('macro7',COMBINATIONS),('macro6_missing',COMBINATIONS[:-1])]:
            all_points[(method,view)]=np.mean([all_points[(method,'combination_'+code)] for code in codes],axis=0)
            all_boot[(method,view)]=np.mean([all_boot[(method,'combination_'+code)] for code in codes],axis=0)
    summary=[];paired=[]
    for (method,condition),point in all_points.items():
        ci=np.quantile(all_boot[(method,condition)],[.025,.975],axis=0)
        for j,key in enumerate(METRICS):
            summary.append(dict(method=method,condition=condition,metric=key,mean_5_seeds=float(point[j]),
                                ci_low=float(ci[0,j]),ci_high=float(ci[1,j]),bootstrap_replicates=2000,patients=len(patients),admissions=len(c)))
    for (method,condition),point in all_points.items():
        if method=='proposed' or ('proposed',condition) not in all_points: continue
        # Same cases, seeds and bootstrap patient draws on both sides.
        delta=all_points[('proposed',condition)]-point
        ci=np.quantile(all_boot[('proposed',condition)]-all_boot[(method,condition)],[.025,.975],axis=0)
        for j,key in enumerate(METRICS):
            paired.append(dict(comparison='proposed minus '+method,condition=condition,metric=key,difference=float(delta[j]),
                               ci_low=float(ci[0,j]),ci_high=float(ci[1,j]),direction='lower_is_better' if key in ('Brier','ECE','loss') else 'higher_is_better'))
    pd.DataFrame(summary).to_csv(out/'metrics_mean_and_patient_ci.csv',index=False)
    pd.DataFrame(per_seed).to_csv(out/'metrics_each_seed.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'paired_differences.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/'calibration_bins.csv',index=False)
    report(c,lock,pd.DataFrame(summary),pd.DataFrame(paired))
    write('RESULTS_COMPLETE.json',dict(status='COMPLETE',admissions=len(c),patients=len(patients),deaths=int(y.sum()),
          model_tasks=510,raw_method_conditions=len(groups),macro_conditions=16,bootstrap_replicates=2000,
          bootstrap_seed=20260908,bootstrap_single_class_rejected=rejected,statistic='mean of five seed metrics; not ensemble probability',
          threshold=.5,calibration_fitted=False,training=False,pvalues_computed=False,statistics_code_sha256=sha(Path(__file__)),
          data_lock_sha256=sha(HERE/'DATA_LOCK.json'),model_lock_sha256=sha(HERE/'MODEL_LOCK.json'),
          outputs={str(p.relative_to(HERE)):sha(p) for p in out.glob('*') if p.is_file()}))
    write('STATUS.json',dict(status='COMPLETE',admissions=len(c),patients=len(patients),deaths=int(y.sum()),tasks=510,training=False))
    log('supplementary_validation_complete',admissions=len(c),patients=len(patients),deaths=int(y.sum()))

def report(c,lock,s,paired):
    def number(method,condition,metric,ci=False):
        r=s[(s.method==method)&(s.condition==condition)&(s.metric==metric)].iloc[0]
        v=f'{r.mean_5_seeds:.4f}'
        return v+f' [{r.ci_low:.4f}, {r.ci_high:.4f}]' if ci else v
    text=['# 早期胸片补充验证结果','',
          '## 数据与方法','',
          f'- 最终{len(c):,}次住院、{c.subject_id.nunique():,}名患者，院内死亡{int(c.hospital_expire_flag.sum())}例（{c.hospital_expire_flag.mean():.2%}）。',
          f'- 起始4,345次候选住院，排除{lock["excluded_admissions"]}次；具体原因见prepared/cohort_exclusions.csv（同一病例可能有多个原因）。',
          '- 与Symile全部划分的患者、住院、CXR及ECG标识/路径重叠均为0。',
          f'- CXR允许0–72小时，实际所选均为前24小时；固定预测时点范围为入院后{c.anchor_hours.min():.2f}–{c.anchor_hours.max():.2f}小时。',
          '- 复用原50项化验与导联处理、训练集截尾/插补/标准化参数、正式封存模型。没有重新训练、调参、选种子、改阈值或再校准。',
          '- 原7种模态组合、5档缺失率；五种子共510个模型—场景评价。下表是五种子指标均值，不是概率集成。',
          '- 95%区间为患者簇2000次重采样；包含同一患者的全部住院，并对各模型使用相同抽样。仅提供补充描述及配对区间，不进行新增显著性筛选。',
          '', '## 完整三模态','', '| 模型 | AUPRC [95%区间] | AUROC | Brier | ECE |','|---|---:|---:|---:|---:|']
    for m in ('proposed','weighted_fusion','complete_concat','complete_transformer','proposed_no_consistency','combination_specific','medfuse_style','drfuse_style'):
        text.append(f'| {m} | {number(m,"combination_111","AUPRC",True)} | {number(m,"combination_111","AUROC")} | {number(m,"combination_111","Brier")} | {number(m,"combination_111","ECE")} |')
    text+=['','## 六种不完整模态组合的宏平均','',
           '每种组合先计算指标，再等权平均；不混合病例概率。','',
           '| 模型 | AUPRC [95%区间] | AUROC | Brier |','|---|---:|---:|---:|']
    for m in MISSING:
        text.append(f'| {m} | {number(m,"macro6_missing","AUPRC",True)} | {number(m,"macro6_missing","AUROC")} | {number(m,"macro6_missing","Brier")} |')
    text+=['','## 主模型各模态组合','',
           '代码顺序为CXR / ECG / Labs，1表示可用。','',
           '| 组合 | AUPRC [95%区间] | AUROC | 敏感度（阈值0.5） | Brier |','|---|---:|---:|---:|---:|']
    for code in COMBINATIONS:
        k='combination_'+code
        text.append(f'| {code} | {number("proposed",k,"AUPRC",True)} | {number("proposed",k,"AUROC")} | {number("proposed",k,"Sensitivity")} | {number("proposed",k,"Brier")} |')
    text+=['','## 主模型各缺失率','',
           '缺失率指至少缺一个模态的住院比例，不是每个模态独立丢失概率。','',
           '| 缺失率 | AUPRC [95%区间] | AUROC | Brier |','|---|---:|---:|---:|']
    for rate in RATES:
        k=f'rate_{rate:.1f}'
        text.append(f'| {rate:.0%} | {number("proposed",k,"AUPRC",True)} | {number("proposed",k,"AUROC")} | {number("proposed",k,"Brier")} |')
    text+=['','## 解读边界','',
           '- 这是同一MIMIC体系内的独立患者、早期胸片补充验证；不是外部医院验证，也不是原24–72小时胸片协议复现。',
           '- 已登记CXR源模型采用ImageNet1K_V1初始化，ECG源模型采用随机初始化；本次没有新增或替换预训练权重。',
           '- 更早的胸片、化验在预测时点的可用性及死亡率均可能改变性能。不能仅凭与原测试集AUPRC的高低推断提升或下降原因。',
           '- AUROC只衡量排序，Brier/ECE与校准分箱表用于检查概率准确性；固定0.5下的敏感度另行报告，不能宣称满足临床使用要求。',
           '- 结果无论好坏均保留；本次数据不能继续用于调参后再称为未见过的额外验证。',
           '', '## 文件','',
           '- data/cohort.csv：最终病例与时间、原始数据路径。',
           '- PROTOCOL.md：实际执行协议及与原研究的区别。',
           '- DATA_LOCK.json / MODEL_LOCK.json：冻结数据、掩码、参数及模型来源。',
           '- results/metrics_each_seed.csv：全部510项评价。',
           '- results/metrics_mean_and_patient_ci.csv：五种子均值及患者级区间。',
           '- results/paired_differences.csv：同病例配对差值及区间。',
           '- results/calibration_bins.csv：逐种子、逐场景的15箱校准数据。',
           '- predictions/：逐住院logits，行顺序严格对应data/cohort.parquet；概率为sigmoid(logit)。', '']
    (HERE/'RESULTS.md').write_text('\n'.join(text),encoding='utf-8')

if __name__=='__main__':
    try:
        with threadpool_limits(limits=1): main()
    except Exception as exc:
        write('STATUS.json',dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc()));raise
