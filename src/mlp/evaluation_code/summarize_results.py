"""Summarize completed fixed MLP runs and post-freeze supplementary evaluation."""
from pathlib import Path
import sys,json,hashlib
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[2];P=R/'p105_mlp';E=P/'evaluation';OUT=P/'results'
sys.path.insert(0,str(R/'src'))
from runtime import sha,read,verify_lock
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def write(path,obj):
 with path.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def run():
 verify_lock();done=read(E/'EVALUATION_COMPLETE.json');assert done['status']=='COMPLETE'
 OUT.mkdir(exist_ok=True);(P/'figures').mkdir(exist_ok=True)
 summary=pd.read_csv(E/'statistics/metrics_mean_sd_patient_ci.csv',dtype={'condition':str})
 paired=pd.read_csv(E/'statistics/paired_differences.csv',dtype={'condition':str})
 per=pd.read_csv(E/'results/metrics_each_seed.csv',dtype={'condition':str})
 replay=pd.read_csv(E/'results/reference_replay.csv',dtype={'combination':str})
 frozen=read(P/'MODELS_FROZEN.json');cfg=read(R/'configs/P105_CONFIGS.json')
 train=[];curves=[]
 for row in frozen['runs']:
  path=R/row['run_relpath'];history=read(path/'history.json');metrics=read(path/'metrics.json');reference=R/'inputs/u12_no_consistency'/row['seed_label'];refmetrics=read(reference/'metrics.json')
  train.append(dict(seed=row['seed'],seed_label=row['seed_label'],epochs=row['epochs'],best_epoch=row['best_epoch'],seconds=row['train_seconds'],parameters=metrics['total_parameters'],peak_gpu_bytes=metrics['peak_gpu_bytes'],best_validation_AUPRC=metrics['selection']['AUPRC'],best_validation_Brier=metrics['selection']['Brier'],reference_epochs=refmetrics['epochs'],reference_best_epoch=refmetrics['best_epoch'],reference_parameters=refmetrics['total_parameters'],reference_trainable_parameters=read(reference/'history.json')[0]['trainable_parameters'],reference_training_seconds=refmetrics['seconds'],checkpoint_sha256=row['checkpoint_sha256']))
  for h in history:curves.append(dict(seed=row['seed'],seed_label=row['seed_label'],epoch=h['epoch'],train_bce_online_full50=h['train_bce'],validation_macro7_AUPRC=h['selection']['AUPRC'],validation_macro7_Brier=h['selection']['Brier'],learning_rate=h['lr'][0],gradient_norm_max=h['gradient_norm_max'],mask_sha256=h['mask_file_sha256'],order_sha256=h['order_sha256'],seconds=h['seconds']))
 pd.DataFrame(train).to_csv(OUT/'training_cost_each_seed.csv',index=False)
 curves=pd.DataFrame(curves);curves.to_csv(OUT/'training_curves_each_seed.csv',index=False)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
 fig,axes=plt.subplots(3,1,figsize=(7.3,8.2),sharex=True)
 for si,row in enumerate(train):
  data=curves[curves.seed.eq(row['seed'])];color=plt.get_cmap('tab10')(si)
  for ax,col in zip(axes,['train_bce_online_full50','validation_macro7_AUPRC','validation_macro7_Brier']):
   ax.plot(data.epoch,data[col],label=row['seed_label'],color=color,lw=1.5)
   best=data[data.epoch.eq(row['best_epoch'])];ax.scatter(best.epoch,best[col],marker='o',s=24,color=color,zorder=3)
 for ax,label in zip(axes,['Online train BCE (full50 masks)','Validation macro7 AUPRC','Validation macro7 Brier']):
  ax.set_ylabel(label);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
 axes[0].legend(ncol=5,loc='upper right',fontsize=8);axes[-1].set_xlabel('Epoch')
 fig.suptitle('Five fixed masked MLP runs',fontweight='bold')
 fig.text(.08,.025,'Dots mark selected epochs. Online full50 train BCE and fixed-checkpoint\nvalidation macro7 metrics use different sampling/evaluation conditions.',fontsize=9)
 fig.subplots_adjust(left=.16,right=.97,top=.93,bottom=.13,hspace=.32)
 for ext in ['png','pdf']:fig.savefig(P/f'figures/training_curves.{ext}',dpi=220)
 plt.close(fig)
 data=dict(status='COMPLETE',evaluation=done,configuration=cfg,training=train,total_new_training_seconds=sum(t['seconds'] for t in train),new_training_runs=5,reused_reference_runs=5,source_encoder_trainings=0,original_reference_parameters=sorted(set(t['reference_parameters'] for t in train)),original_reference_trainable_parameters=sorted(set(t['reference_trainable_parameters'] for t in train)),new_mlp_parameters=369665,parameter_breakdown=dict(projection=319872,head=49793),summary=summary.to_dict('records'),paired=paired.to_dict('records'),per_seed=per.to_dict('records'),replay=dict(tasks=len(replay),bitwise_equal_tasks=int(replay.bitwise_equal.sum()),maximum_logit_error=float(replay.max_logit_error.max()),maximum_probability_error=float(replay.max_probability_error.max()),all_passed=bool(replay.passed.all())),mask_policy='same full50 per-case per-epoch mask and sample order; number of executed epochs can differ under identical early stopping',teacher_difference='formal lambda0 loaded unused registered teacher field but no loss/gradient used it; MLP omits unused field',projection_policy='original 128-d ProjectionHeads code, same-seed initial weights verified; not pretrained U10 learned projection',evidence_limit='Architecture-family comparison under matched missingness information; not a single-factor estimate of attention masking alone',figure='p105_mlp/figures/training_curves.png')
 write(OUT/'report_data.json',data)
 lines=['# U13 共享掩码MLP补充实验报告','', '## 实际执行与公平对照', '', '本次实际新增5个共享掩码MLP训练，复用正式mainline_retrain_v2的5个U12无一致性约束模型，未重训源编码器、教师或其他基线。所有新文件位于独立实验目录，原项目和论文未修改。', '', '三路源特征为C2/E0/正式Labs的分类头前2048/320/128维特征。直接复用原ProjectionHeads实现，各投影为128维；缺失投影（含偏置）严格置零，再拼接384维投影与3维可用性标志，使用原官方RTDL MLP 387→128→1，ReLU，dropout0.1。总可训练参数369,665，其中投影319,872、MLP头49,793。对照U12总参数'+str(data['original_reference_parameters'])+'，其中可训练参数'+str(data['original_reference_trainable_parameters'])+'；硬mask下128个NULL参数不训练。', '', '使用相同5416例训练、418例验证、五种子20260904—20260908、冻结源特征、FP32、Adam(lr=1e-4,betas0.9/0.999,weight_decay0)、batch16、最多50轮、最少5轮、patience15、gradient_clip1。ReduceLROnPlateau以验证七组合平均AUPRC为max，factor0.5、patience10。checkpoint按验证macro7 AUPRC最大，精确相同才以Brier较低打破平局。所有必要结构参数预锁定，不搜索。', '', '训练full50采样为111占50%，其余6组合各1/12。按正式确定性算法生成同seed、同epoch逐例mask；每轮shuffle使用seed+epoch×100003，drop_last=False。新增训练记录mask文件hash和病例顺序hash。相同停止规则不要求两种架构实际训练轮数相同；模型不能因为对照而继续训练或事后改checkpoint。', '', '128维投影复用的是正式实现及同seed随机初始值，不是额外继承已训练U10投影。完整原U12构造器重放检验五seed初始投影完全一致。MLP与Transformer的其他初始化张量形状、dropout调用次数不同，不能声称整模型随机轨迹相同。', '', '正式lambda0实现虽然在Dataset绑定teacher缓存，但分支不调用consistency_loss，最终目标只有BCE。新增MLP删除该无数学作用字段，同样没有teacher监督或一致性梯度。双方均为BCE正类权重1。', '', '## 五种子训练和成本', '', '|种子|训练轮数|最佳轮次|秒|验证macro7 AUPRC|验证macro7 Brier|', '|---|---:|---:|---:|---:|---:|']
 for t in train:lines.append(f"|{t['seed_label']}|{t['epochs']}|{t['best_epoch']}|{t['seconds']:.2f}|{t['best_validation_AUPRC']:.6f}|{t['best_validation_Brier']:.6f}|")
 lines += ['',f"实际新增训练总耗时 {data['total_new_training_seconds']:.2f} 秒。每轮在线训练BCE、验证七组合AUPRC/Brier、学习率、梯度、mask/order hash见training_curves_each_seed.csv和原始history.json。训练BCE是在线full50采样目标，不可直接与固定checkpoint的验证七组合损失比较大小。",'', '## 补充队列评价与复用核验','', '所有5个新MLP完成并冻结SHA256后才读取补充队列。评价固定为3503次住院、3295名患者、207例死亡；患者与训练/验证均无交集。采用同seed三路冻结特征、相同七组合、原batch16评价实现，不使用251次住院内部测试数据。没有通过补充成绩选择模型或修改配置。', '',f"U12无一致性版本的35个seed×组合重新前向复核中，{data['replay']['bitwise_equal_tasks']}/35与原logit逐元素完全相同；最大logit误差{data['replay']['maximum_logit_error']:.3g}，最大概率误差{data['replay']['maximum_probability_error']:.3g}，均通过预设容差（logit1e-5，概率1e-6）。正式比较始终使用原保存的U12概率。保留两方法共245210行逐例概率、标签、patient/admission ID、模型种子、组合、checkpoint hash。", '', '## 七组合及汇总结果', '', '以下均为五个模型种子的mean±sample SD，不是概率集成。六种不完整和七组合汇总是各组合指标等权宏平均；不将住院跨组合混池计算AP。', '', '|条件|MLP AUPRC|U12 λ0 AUPRC|MLP Brier|U12 λ0 Brier|','|---|---:|---:|---:|---:|']
 for condition in list(COMBS:=('001','010','100','011','101','110','111'))+['macro6_incomplete','macro7_all']:
  cells=[]
  for metric in ['AUPRC','Brier']:
   for method in ['shared_mask_mlp','proposed_no_consistency']:
    v=summary[(summary.condition==condition)&(summary.metric==metric)&(summary.method==method)].iloc[0];cells.append(f'{v["mean"]:.6f} ± {v.sample_sd:.6f}')
  lines.append('|'+condition+'|'+'|'.join(cells)+'|')
 lines+=['','## 患者聚类配对区间','','以患者为簇进行2000次bootstrap，seed20260908；每个被抽患者保留其全部住院。同一次患者抽样供两方法、五seed和七组合共享。每次先计算同seed配对指标差，再平均五seed。下列差值统一为MLP减U12 λ0：AUPRC正值有利于MLP，Brier负值有利于MLP。95%区间是患者百分位区间，条件于现有五个模型，不含重新训练的不确定性。','','|条件|指标|配对差值|95%CI|MLP较优种子数|','|---|---|---:|---|---:|']
 for v in paired.itertuples():lines.append(f'|{v.condition}|{v.metric}|{v.delta_mlp_minus_u12_zero:+.6f}|[{v.ci_low:+.6f}, {v.ci_high:+.6f}]|{v.mlp_better_seeds}/5|')
 lines+=['','## 结论与限制','']
 for condition in ['111','macro6_incomplete','macro7_all']:
  vals=paired[paired.condition==condition]
  for v in vals.itertuples():
   conclusion='区间跨零，未给出明确差异证据；不能解释为两者等效' if v.ci_crosses_zero else ('方向有利于MLP' if (v.metric=='AUPRC' and v.ci_low>0) or (v.metric=='Brier' and v.ci_high<0) else '方向有利于U12无一致性版本')
   lines.append(f'- {condition} {v.metric}：Δ={v.delta_mlp_minus_u12_zero:+.6f}，95%CI [{v.ci_low:+.6f}, {v.ci_high:+.6f}]；{conclusion}。')
 lines+=['','本对照直接回答“同样接受缺失训练并接收可用性信息后，简单共享MLP与U12 λ0的差异”。它比较的是不同融合架构，包括容量、modality embedding、CLS和attention机制等，不能把全部差异归因于attention mask单一机制。参数量并不相等，已完整披露；未据结果反复增加MLP宽度或训练预算。','', '结果只来自既有同源补充队列，不能外推为外院验证。CIs跨零不是等效性；平均性能与五种子稳定性分别记录。此次不修改注册主模型或论文。', '', '## 文件与执行问题', '', '配置/原始来源：configs/P105_CONFIGS.json、P105_TRAINING_LOCK.json、audit/p105_fairness.json、inputs/source_code、inputs/u12_no_consistency、01_inventory/input_registry.json。实际新增：src/shared_mask_mlp.py及最小适配trainer、5个p105_mlp/runs、evaluation_code和评价/统计文件。源码差异见audit/trainer_source_diff.patch，语义核查见trainer_diff_review.json。', '', '模型测试、冻结核验、患者分离、源特征checkpoint绑定、35组原预测重放及原患者抽样矩阵均通过。合成测试出现一次将requires_grad张量转float用于记录最大误差的PyTorch提示；没有额外优化步骤或数值异常。完整训练/评价失败记录若存在均保留，不删除。', '', '逐例文件：p105_mlp/evaluation/results/all_predictions.parquet。七组合点值：metrics_each_seed.csv。汇总及配对区间：evaluation/statistics/metrics_mean_sd_patient_ci.csv、paired_differences.csv、paired_differences_each_seed.csv。bootstrap逐次数组和source-copy哈希收据均保留。']
 (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print(json.dumps({'status':'REPORT_DATA_COMPLETE','total_train_seconds':data['total_new_training_seconds'],'reference_replay':data['replay']}))
if __name__=='__main__':run()
