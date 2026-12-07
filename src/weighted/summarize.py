"""S05 presentation from completed results only. No model selection or inference."""
import json
from pathlib import Path
import model_bridge as b
from weighted_w2_common import BASE,save_json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=BASE/'evaluation/statistics';F=BASE/'evaluation/figures';F.mkdir(parents=True,exist_ok=True)
labels={'w0':'W0: original','w1':'W1: available-slot','w2':'W2: missing-trained','proposed':'Our model','proposed_no_consistency':'Without consistency'}
colors={'w0':'#8c8c8c','w1':'#bd5c2e','w2':'#2171b5','proposed':'#238b45','proposed_no_consistency':'#756bb1'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
assert (O/'STATISTICS_COMPLETE.json').exists()
s=pd.read_csv(O/'metrics_mean_sd_patient_ci.csv');d=pd.read_csv(O/'paired_differences.csv');seedtable=pd.read_csv(O/'metrics_each_seed.csv')
train=[]
fig,axes=plt.subplots(1,2,figsize=(11,4))
for i,seed in enumerate(b.SEEDS):
 h=b.read(BASE/f'runs/w2_seed{i+1:02}/history.json');done=b.read(BASE/f'runs/w2_seed{i+1:02}/COMPLETE.json');epoch=[r['epoch'] for r in h]
 axes[0].plot(epoch,[r['train_bce'] for r in h],label=f'S{i+1}');axes[1].plot(epoch,[r['selection']['AUPRC'] for r in h],label=f'S{i+1}')
 train.append({'seed':seed,'epochs':done['epochs'],'best_epoch':done['best_epoch'],'best_validation_macro7_AUPRC':h[done['best_epoch']-1]['selection']['AUPRC'],'best_validation_macro7_Brier':h[done['best_epoch']-1]['selection']['Brier'],'train_seconds':done['training_seconds'],'trainable_parameters':done['trainable_parameters'],'checkpoint_sha256':done['best_checkpoint_sha256']})
axes[0].set(xlabel='Epoch',ylabel='Online training BCE',title='W2 classification loss during optimization');axes[1].set(xlabel='Epoch',ylabel='Validation macro7 AUPRC',title='W2 fixed seven-view checkpoint criterion');axes[1].legend(ncol=3);fig.tight_layout();fig.savefig(F/'W2_five_seed_training_curves.png');plt.close(fig)
pd.DataFrame(train).to_csv(O/'W2_training_summary.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(12,4.3));conditions=('111','macro6_missing','macro7');methods=tuple(labels)
for j,key in enumerate(('AUPRC','Brier')):
 for k,m in enumerate(methods):
  q=s[s.model_id.eq(m)&s.metric.eq(key)].set_index('condition').loc[list(conditions)]
  x=np.arange(3)+(k-2)*.14;y=q.mean_5_seeds.to_numpy();err=np.vstack([y-q.ci95_low.to_numpy(),q.ci95_high.to_numpy()-y])
  axes[j].errorbar(x,y,yerr=err,fmt='o',capsize=3,color=colors[m],label=labels[m],markersize=4)
 axes[j].set_xticks(np.arange(3),['Complete111','Six incomplete','All seven']);axes[j].set_ylabel(key);axes[j].grid(axis='y',alpha=.2)
axes[1].legend(fontsize=8);fig.suptitle('Five-seed metric mean and patient-cluster 95% CI (3503 admissions)');fig.tight_layout();fig.savefig(F/'Weighted_comparison_95CI.png');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(12,3.8));edges=np.linspace(0,1,31)
for ax,code in zip(axes,('001','010','011')):
 for m in ('w0','w1','w2','proposed'):
  hist=[]
  for seed in b.SEEDS:
   q=pd.read_parquet(BASE/f'evaluation/predictions/{m}/{seed}.parquet',columns=['modality_mask','probability']);p=q.loc[q.modality_mask.eq(code),'probability'].to_numpy();hist.append(np.histogram(p,bins=edges)[0]/len(p))
  ax.step(edges[:-1],np.mean(hist,axis=0),where='post',label=labels[m],color=colors[m])
 ax.set(xlabel='Predicted death probability',ylabel='Mean fraction per probability bin',title='No CXR: '+code);ax.grid(alpha=.15)
axes[-1].legend(fontsize=8);fig.tight_layout();fig.savefig(F/'No_CXR_probability_distributions.png');plt.close(fig)
lines=['# S05 加权融合独立补充结果','', '本次仅新增 W2 五种子融合训练；原模型、编码器、队列和历史结果均保留。W1仅修改原W0缺失推理的权重与最终分支屏蔽。','', '## 训练记录','', '| seed | 实际轮次 | 最佳轮次 | 验证macro7 AUPRC | 验证macro7 Brier | 参数量 |','|---|---:|---:|---:|---:|---:|']
for x in train:lines.append(f"|{x['seed']}|{x['epochs']}|{x['best_epoch']}|{x['best_validation_macro7_AUPRC']:.6f}|{x['best_validation_macro7_Brier']:.6f}|{x['trainable_parameters']}|")
lines+=['','## 3,503次住院结果','', '每个种子先计算指标，再报告5种子均值及样本SD。括号为固定模型下2,000次共享患者簇bootstrap的95%区间，非种子置信区间。','', '| 方法 | 条件 | AUPRC：均值±SD [95%CI] | Brier：均值±SD [95%CI] |','|---|---|---|---|']
for m in methods:
 for c in conditions:
  row=[]
  for key in ('AUPRC','Brier'):
   x=s[(s.model_id==m)&(s.condition==c)&(s.metric==key)].iloc[0];row.append(f'{x.mean_5_seeds:.6f}±{x.sample_SD:.6f} [{x.ci95_low:.6f}, {x.ci95_high:.6f}]')
  lines.append(f'|{labels[m]}|{c}|'+ '|'.join(row)+'|')
lines+=['','## 手册Table4所需配对比较','', '| 比较（明确方向） | 条件 | 指标 | 差值 [95%CI] |','|---|---|---|---|']
selected=d[d.contrast.isin(['w1 minus proposed','w2 minus proposed','w2 minus proposed_no_consistency'])&d.condition.eq('macro6_missing')&d.metric.isin(['AUPRC','Brier'])]
selected.to_csv(O/'Table4_added_rows_paired.csv',index=False)
for x in selected.itertuples():lines.append(f'|{x.contrast}|{x.condition}|{x.metric}|{x.mean_difference:+.6f} [{x.ci95_low:+.6f}, {x.ci95_high:+.6f}]|')
lines+=['','完整7组合、每seed与全部预定比较见 metrics_each_seed.csv、metrics_mean_sd_patient_ci.csv、paired_differences.csv。无CXR三组合的逐seed概率分布见 no_CXR_probability_distribution_each_seed.csv。','', '检查记录：evaluation/deterministic_checks.json。源模型与原始特征只读；无教师、无校准、无内部251评价数据。','', 'W2与Without consistency的训练样本、full50分配及批次顺序一致，但网络容量不同。旧Without consistency源码加载教师缓存但系数0，W2不加载教师。区间跨0不表示等效。','', '工程记录：评价前发现预登记清单缺少W1相对Our的比较，已在读取评价标签和预测前补齐并保留旧锁；没有改变训练设置。']
(BASE/'evaluation/S05_WEIGHTED_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
save_json(BASE/'evaluation/PRESENTATION_COMPLETE.json',{'status':'COMPLETE','figures':[{'path':str(p),'sha256':b.sha(p)} for p in F.glob('*.png')],'report':str(BASE/'evaluation/S05_WEIGHTED_RESULTS.md'),'statistics_complete_sha256':b.sha(O/'STATISTICS_COMPLETE.json')})
print('S05_WEIGHTED_PRESENTATION_COMPLETE')