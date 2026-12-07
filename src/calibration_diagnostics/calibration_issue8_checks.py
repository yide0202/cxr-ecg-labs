"""Read-only issue-8 calibration audit from frozen supplementary logits.
No source imports, training, prediction generation, calibration fitting or threshold selection.
All output is aggregate and written only under the current paper workspace.
"""
from pathlib import Path
import csv, json, hashlib
import numpy as np

SOURCE = Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/supplementary_validation_cxr_early_v1')
OUT = Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/_work/teacher_4_10_20261026')
SEEDS = list(range(20260904, 20260909))
CODES = ['001','010','100','011','101','110','111']
NAMES = dict(zip(CODES,['Labs only','ECG only','CXR only','ECG + Labs','CXR + Labs','CXR + ECG','CXR + ECG + Labs']))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def csvread(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def csvwrite(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

files=[SOURCE/'DATA_LOCK.json',SOURCE/'INFERENCE_COMPLETE.json',SOURCE/'MODEL_LOCK.json',SOURCE/'RESULTS_COMPLETE.json',SOURCE/'data/cohort.csv',SOURCE/'results/metrics_each_seed.csv',SOURCE/'results/metrics_mean_and_patient_ci.csv',SOURCE/'results/calibration_bins.csv',SOURCE/'statistics_report.py']
source_hashes={str(p):sha(p) for p in files}
data_lock=json.loads((SOURCE/'DATA_LOCK.json').read_text(encoding='utf-8'))
infer_lock=json.loads((SOURCE/'INFERENCE_COMPLETE.json').read_text(encoding='utf-8'))
result_lock=json.loads((SOURCE/'RESULTS_COMPLETE.json').read_text(encoding='utf-8'))
assert sha(SOURCE/'data/cohort.csv')==data_lock['data_files']['data/cohort.csv']
assert sha(SOURCE/'DATA_LOCK.json')==result_lock['data_lock_sha256']
assert sha(SOURCE/'MODEL_LOCK.json')==infer_lock['model_lock_sha256']==result_lock['model_lock_sha256']
for name in ['metrics_each_seed.csv','metrics_mean_and_patient_ci.csv','calibration_bins.csv']:
    rel='results/'+name
    assert sha(SOURCE/rel)=={k.replace(chr(92),'/'):v for k,v in result_lock['outputs'].items()}[rel]
cohort=csvread(SOURCE/'data/cohort.csv')
y=np.array([int(r['hospital_expire_flag']) for r in cohort],dtype=np.int64)
assert len(y)==3503 and y.sum()==207
assert len({r['subject_id'] for r in cohort})==3295
prev=float(y.mean());constant=float(np.mean((prev-y)**2))
assert abs(constant-prev*(1-prev))<1e-15
ref_metrics={(int(r['seed']),r['condition']):r for r in csvread(SOURCE/'results/metrics_each_seed.csv') if r['method']=='proposed'}
ref_bins={(int(r['seed']),r['condition'],int(r['bin'])):r for r in csvread(SOURCE/'results/calibration_bins.csv') if r['method']=='proposed'}
bins=[];metrics=[];errors=[];checks=0
for seed in SEEDS:
    pfile=SOURCE/f'predictions/{seed}/proposed/logits.npz'
    assert sha(pfile)=={k.replace(chr(92),'/'):v for k,v in infer_lock['prediction_files'].items()}[str(pfile.relative_to(SOURCE)).replace('\\','/')]
    source_hashes[str(pfile)]=sha(pfile)
    with np.load(pfile,allow_pickle=False) as z:
        for code in CODES:
            cond='combination_'+code
            logits=z[cond].astype(np.float64)
            assert logits.shape==(3503,) and np.isfinite(logits).all()
            # Numerically stable sigmoid, equivalent to scipy.special.expit in source.
            p=np.empty_like(logits);positive=logits>=0
            p[positive]=1/(1+np.exp(-logits[positive]))
            ex=np.exp(logits[~positive]);p[~positive]=ex/(1+ex)
            assert ((p>=0)&(p<=1)).all()
            bs=float(np.mean((p-y)**2))
            diff=abs(bs-float(ref_metrics[(seed,cond)]['Brier']));errors.append(diff)
            assert diff<1e-12
            index=np.minimum((p*15).astype(int),14)
            ece=0.
            for b in range(15):
                take=index==b;n=int(take.sum());deaths=int(y[take].sum())
                mean=float(p[take].mean()) if n else None
                obs=deaths/n if n else None
                saved=ref_bins[(seed,cond,b)]
                assert n==int(saved['count'])
                if n:
                    assert abs(mean-float(saved['mean_probability']))<1e-12
                    assert abs(obs-float(saved['observed_mortality']))<1e-12
                    ece+=n/len(y)*abs(mean-obs)
                else:
                    assert saved['mean_probability']=='' and saved['observed_mortality']==''
                checks+=1
                bins.append(dict(seed=seed,input_combination=code,available_inputs=NAMES[code],bin=b+1,lower_inclusive=b/15,upper=(b+1)/15,upper_inclusive=b==14,admissions=n,deaths=deaths,mean_predicted_risk=mean,observed_death_fraction=obs))
            assert abs(ece-float(ref_metrics[(seed,cond)]['ECE']))<1e-12
            assert sum(r['admissions'] for r in bins if r['seed']==seed and r['input_combination']==code)==3503
            assert sum(r['deaths'] for r in bins if r['seed']==seed and r['input_combination']==code)==207
            metrics.append(dict(seed=seed,input_combination=code,available_inputs=NAMES[code],admissions=3503,deaths=207,event_rate=prev,brier=bs,constant_risk_brier=constant,brier_minus_constant=bs-constant,brier_skill_vs_same_sample_constant=1-bs/constant,ece=ece))

summary=[]
for code in CODES:
    rows=[r for r in metrics if r['input_combination']==code]
    v=np.array([r['brier'] for r in rows])
    summary.append(dict(input_combination=code,available_inputs=NAMES[code],brier_mean=float(v.mean()),brier_sd=float(v.std(ddof=1)),brier_min=float(v.min()),brier_max=float(v.max()),constant_risk_brier=constant,brier_minus_constant=float(v.mean()-constant),brier_skill_vs_same_sample_constant=float(1-v.mean()/constant)))
missing_brier=float(np.mean([r['brier'] for r in metrics if r['input_combination']!='111']))
full_brier=float(np.mean([r['brier'] for r in metrics if r['input_combination']=='111']))
full_bins=[r for r in bins if r['input_combination']=='111']
range_rows=[]
for b in range(1,16):
    rs=[r for r in full_bins if r['bin']==b];occupied=[r for r in rs if r['admissions']]
    row=dict(bin=b,lower_inclusive=(b-1)/15,upper=b/15,admissions_min=min(r['admissions'] for r in rs),admissions_max=max(r['admissions'] for r in rs),deaths_min=min(r['deaths'] for r in rs),deaths_max=max(r['deaths'] for r in rs),mean_predicted_risk_min=min(r['mean_predicted_risk'] for r in occupied),mean_predicted_risk_max=max(r['mean_predicted_risk'] for r in occupied),observed_death_fraction_min=min(r['observed_death_fraction'] for r in occupied),observed_death_fraction_max=max(r['observed_death_fraction'] for r in occupied),occupied_seeds=len(occupied))
    range_rows.append(row)
csvwrite('calibration_per_seed_bins_all_seven.csv',bins)
csvwrite('calibration_complete_input_bins.csv',full_bins)
csvwrite('calibration_complete_input_bin_ranges.csv',range_rows)
csvwrite('calibration_brier_per_seed.csv',metrics)
csvwrite('calibration_brier_summary.csv',summary)
report=dict(status='passed',admissions=3503,patients=3295,deaths=207,event_rate=prev,constant_risk_brier=constant,complete_input_brier=full_brier,six_incomplete_macro_brier=missing_brier,complete_input_improvement=constant-full_brier,six_incomplete_improvement=constant-missing_brier,complete_input_skill=1-full_brier/constant,six_incomplete_skill=1-missing_brier/constant,bin_rows_checked=checks,full_input_bin_rows=75,max_brier_difference_from_saved=max(errors),highest_bin=(range_rows[-1]),method='five separately scored fits; 15 equal-width bins fixed as in original statistics; empty bin risk/observed fractions remain missing; no pooled seeds or scored ensemble',constant_reference_scope='event rate estimated from this same evaluation cohort; retrospective descriptive benchmark, not a deployable risk model or independent calibration fit',limitations='high-risk bin occupancy is small and seed dependent; no calibration slope/intercept fit, no network retraining, no threshold search',source_hashes=source_hashes)
(OUT/'calibration_issue8_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
md=['# 第8项冻结预测概率核验','',f'- 原始输入：{SOURCE}','- 原始文件严格只读；没有训练、重新推理、校准拟合或阈值选择。',f'- 3503次住院、3295名患者、207次死亡；死亡比例 {prev:.10f}。',f'- 所有人赋予同一评价队列死亡比例时，Brier = p(1-p) = {constant:.10f}。这是回顾性描述参照，不能作为独立验证的临床预测模型。',f'- Our model 完整输入五种子Brier均值 {full_brier:.10f}；六种不完整组合宏均值 {missing_brier:.10f}。分别比参照低 {constant-full_brier:.10f} 和 {constant-missing_brier:.10f}。',f'- 35个种子-组合Brier与原始存档最大差 {max(errors):.3g}；525个分箱的n、均值概率、观察死亡率全部对齐。','- 完整输入最高箱[14/15,1]：各种子人数为1、0、0、2、7，死亡数为1、0、0、2、6。不能因其观察比例接近1而声称高风险预测已经可靠。','','## 建议最小正文补充','Methods 3.8: A constant-risk reference assigns the observed supplementary event rate to every admission; its Brier score and the existing 15-bin counts are descriptive checks, not recalibration or threshold selection.','Results / Appendix A.2: The same-cohort constant-risk reference had Brier 0.0556, compared with 0.0477 for complete input and 0.0508 across incomplete combinations. Complete-input bin counts ranged from zero to seven in the highest risk bin across seeds, limiting high-risk calibration claims.','Discussion: Lower overall Brier error does not establish reliable probabilities in sparsely populated high-risk bins.','','## 可直接使用的完整输入15箱摘要','范围均为五个单独拟合模型的min–max；不是置信区间。人数/死亡数包含空箱，平均预测风险及实际死亡比例仅在非空箱取范围。每个种子的全部精确条目在CSV。','','| 风险范围 | 人数范围 | 死亡数范围 | 平均预测风险范围 | 实际死亡比例范围 | 非空种子数 |','|---|---:|---:|---:|---:|---:|']
for r in range_rows:
    md.append(f"| {r['lower_inclusive']:.4f}–{r['upper']:.4f} | {r['admissions_min']}–{r['admissions_max']} | {r['deaths_min']}–{r['deaths_max']} | {r['mean_predicted_risk_min']:.4f}–{r['mean_predicted_risk_max']:.4f} | {r['observed_death_fraction_min']:.4f}–{r['observed_death_fraction_max']:.4f} | {r['occupied_seeds']}/5 |")
(OUT/'calibration_issue8_report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='source_hashes'},ensure_ascii=False,indent=2))

