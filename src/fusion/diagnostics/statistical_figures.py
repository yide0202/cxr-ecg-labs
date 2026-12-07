"""U14 statistics-only figures. Inputs are frozen analysis CSVs; no model loading.

Each named figure can be regenerated with --only NAME into a fresh output directory
under 08_figures/u14. Existing output artifacts are never overwritten.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'08_figures/u14'
METHODS=['C2','E0','Labs','complete_concat','weighted_fusion','complete_transformer','zerofill_concat','zerofill_weighted','zerofill_transformer','proposed','proposed_no_consistency','combination_specific','medfuse_style','drfuse_style']
MISS=METHODS[6:]
COMBS=['001','010','100','011','101','110','111']
LABELS=dict(zip(METHODS,['CXR (C2)','ECG (E0)','Labs','Concat','Weighted','Transformer','Zero-fill Concat','Zero-fill Weighted','Zero-fill Transformer','Proposed','No consistency','Combination-specific','MedFuse-style','DrFuse-style']))
COLORS=['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7','#56B4E9','#6F4E7C','#6B6B6B']
BASE_CAPTION='五个固定种子的指标均值，不是概率集成；误差棒标明为种子样本SD或患者级95% CI。测试集为 historically exposed internal test（251次住院、249位患者、23例死亡）。统计CI采用9999次共享患者簇重采样，条件于五个固定模型，不包含重新训练/新队列不确定性。'
ENTRIES=[]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read_csv(rel):
    return pd.read_csv(ROOT/'07_analysis'/rel,dtype={'requested_combination':str,'right_combination':str})

def row(df,**keys):
    x=df
    for k,v in keys.items():x=x[x[k].eq(v)]
    if len(x)!=1:raise RuntimeError(f'Expected one source row, got {len(x)}: {keys}')
    return x.iloc[0]

def save(name,fig,data,caption,kind,notes=None):
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[OUT/(name+ext) for ext in ['.csv','.pdf','.png']]
    if any(p.exists() for p in paths):raise RuntimeError('Refusing overwrite: '+name)
    data.to_csv(paths[0],index=False)
    fig.savefig(paths[1],format='pdf',bbox_inches='tight',pad_inches=.10)
    fig.savefig(paths[2],format='png',dpi=300,bbox_inches='tight',pad_inches=.10)
    plt.close(fig)
    ENTRIES.append({'id':name,'type':kind,'caption_zh':caption+' '+BASE_CAPTION,'notes':notes or [],'files':{p.name:sha(p) for p in paths},'rows':len(data)})
    print('FIGURE_COMPLETE',name,flush=True)

def ci_segments(ax,y,means,lo,hi,color):
    # Percentile intervals need not contain the original nonlinear point estimate.
    ax.hlines(y,lo,hi,color=color,lw=1.3)
    ax.scatter(means,y,color=color,s=25,zorder=3)
    ax.vlines(lo,np.asarray(y)-.055,np.asarray(y)+.055,color=color,lw=1)
    ax.vlines(hi,np.asarray(y)-.055,np.asarray(y)+.055,color=color,lw=1)

def full_models(m):
    d=m[m.model.isin(METHODS[:6])&m.metric.isin(['AUPRC','Brier'])].copy()
    fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
    for ax,metric in zip(axs,['AUPRC','Brier']):
        x=pd.DataFrame([row(d,model=mod,metric=metric) for mod in METHODS[:6]])
        y=np.arange(6)
        ax.errorbar(x['mean'],y,xerr=x.sample_sd,fmt='o',color='#0072B2',capsize=3,lw=1.4)
        ax.set_yticks(y,[LABELS[z] for z in METHODS[:6]])
        ax.set_xlabel(metric+' (mean ± seed SD)')
        ax.grid(axis='x',alpha=.2)
    axs[0].invert_yaxis()
    measured=read_csv('calibration/calibration_metrics.csv').prevalence.unique()
    if len(measured)!=1:raise RuntimeError('Different source prevalences')
    prevalence=float(measured[0])
    axs[0].axvline(prevalence,color='0.45',ls=':',label='Prevalence')
    axs[0].legend(loc='lower left',frameon=False)
    save('stat_full_and_unimodal',fig,d,'完整三模态与各单模态，AUPRC越大越好，Brier越小越好；均为各模型原定完整输入条件。横线是五种子样本SD，不是患者CI。Weighted仍是预先锁定full-reference，不因本图排名改变。','point_sd')

def combination_matrix(m,metric):
    d=m[m.model.isin(MISS)&m.suite.eq('7comb')&m.metric.eq(metric)].copy()
    a=np.asarray([[row(d,model=mod,requested_combination=c)['mean'] for c in COMBS] for mod in MISS])
    sd=np.asarray([[row(d,model=mod,requested_combination=c)['sample_sd'] for c in COMBS] for mod in MISS])
    fig,ax=plt.subplots(figsize=(10.4,5.6),layout='constrained')
    cmap='viridis' if metric=='AUPRC' else 'viridis_r'
    im=ax.imshow(a,cmap=cmap,aspect='auto')
    for i in range(8):
        for j in range(7):
            lum=im.cmap(im.norm(a[i,j]));light=.2126*lum[0]+.7152*lum[1]+.0722*lum[2]
            ax.text(j,i,f'{a[i,j]:.3f}\n±{sd[i,j]:.3f}',ha='center',va='center',fontsize=8.5,color='black' if light>.55 else 'white')
    ax.set_xticks(range(7),COMBS);ax.set_yticks(range(8),[LABELS[z] for z in MISS]);ax.set_xlabel('Availability mask [CXR, ECG, Labs]')
    fig.colorbar(im,ax=ax,shrink=.8,label=metric)
    save('stat_7comb_'+metric.lower(),fig,d,f'八种缺失处理方法的全部七个非空组合；每格为{metric}均值±种子样本SD。mask位序为CXR、ECG、Labs，1代表可用。没有删除不利组合；每个组合患者完全相同。','annotated_heatmap')

def rate_curves(m,metric):
    d=m[m.suite.eq('missing_rate')&m.metric.eq(metric)].copy()
    fig,axs=plt.subplots(1,2,figsize=(10.6,4.2),sharey=True,layout='constrained')
    for ax,mods in zip(axs,[MISS[:4],MISS[4:]]):
        for mod in mods:
            q=d[d.model.eq(mod)].sort_values('missing_rate')
            if len(q)!=5:raise RuntimeError('Missing rate rows: '+mod)
            i=MISS.index(mod)
            ax.errorbar(q.missing_rate*100,q['mean'],yerr=q.sample_sd,color=COLORS[i],marker=['o','s','^','D'][i%4],ls='-' if i<4 else '--',label=LABELS[mod],capsize=2,lw=1.25,ms=4)
        ax.set_xticks([10,30,50,70,90]);ax.set_xlabel('Patients with missing modalities (%)');ax.grid(alpha=.2)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.19),frameon=False,ncol=2,fontsize=8)
        if metric.startswith('RPD'):ax.axhline(0,color='0.5',ls=':',lw=1)
    axs[0].set_ylabel(metric.replace('_',' ')+' (mean ± seed SD)')
    save('stat_missing_rate_'+metric.lower(),fig,d,f'五档冻结缺失率下的{metric}，左右面板覆盖全部八种方法；误差棒为种子样本SD。缺失率指被施加预定缺失规则的患者比例，不是单个模态独立缺失概率。RPD=(同seed Weighted完整111指标−当前指标)/Weighted完整111指标，负值保留。','line_sd')

def paired_forest(p):
    d=p[p.left_model.eq('proposed')&p.suite.eq('macro7')&p.metric.isin(['AUPRC','Brier'])].copy()
    mods=[z for z in MISS if z!='proposed']
    fig,axs=plt.subplots(1,2,figsize=(11.1,4.7),sharey=True,layout='constrained')
    for ax,metric in zip(axs,['AUPRC','Brier']):
        q=pd.DataFrame([row(d,right_model=z,metric=metric) for z in mods])
        y=np.arange(len(mods));ci_segments(ax,y,q.difference_left_minus_right,q.ci95_low,q.ci95_high,'#0072B2')
        ax.axvline(0,color='0.45',ls=':');ax.grid(axis='x',alpha=.2)
        ax.set_yticks(y,[LABELS[z] for z in mods]);ax.set_xlabel('Proposed − comparator: '+metric+' (95% CI)')
        lo=min(q.ci95_low.min(),0);hi=max(q.ci95_high.max(),0);span=hi-lo
        ax.set_xlim(lo-.10*span,hi+.63*span)
        for yi,pval in zip(y,q.pvalue_holm):ax.text(hi+.10*span,yi,f'Holm p={pval:.4f}',va='center',fontsize=8)
    axs[0].invert_yaxis()
    save('stat_macro7_paired_forest',fig,d,'主模型与全部七个缺失处理对照的七组合宏平均配对差。正AUPRC差/负Brier差分别有利于主模型。横线为患者级95% CI；Holm在全部214个预定AUPRC/Brier检验上共同校正，不能把未校正CI排除0直接称为多重校正显著。','paired_ci_forest')

def cal_selected(c):
    return c[(c.model.isin(METHODS[:6])&c.suite.isin(['source','complete']))|(c.model.isin(MISS)&c.suite.eq('macro7'))].copy()

def calibration_values(c):
    d=cal_selected(c)
    fig,axs=plt.subplots(1,2,figsize=(11.1,7.6),sharey=True,layout='constrained')
    for ax,metric in zip(axs,['Brier','ECE']):
        a=np.asarray([row(d,model=z,metric=metric,calibration='uncalibrated')['mean'] for z in METHODS])
        b=np.asarray([row(d,model=z,metric=metric,calibration='validation_temperature')['mean'] for z in METHODS])
        y=np.arange(len(METHODS));ax.hlines(y,np.minimum(a,b),np.maximum(a,b),color='0.65',lw=1)
        ax.scatter(a,y,color='#D55E00',marker='s',label='Original',s=26)
        ax.scatter(b,y,color='#0072B2',marker='o',label='Validation T',s=26)
        ax.set_yticks(y,[LABELS[z]+(' [macro7]' if z in MISS else '') for z in METHODS]);ax.set_xlabel(metric+' (five-seed mean)');ax.grid(axis='x',alpha=.2)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),frameon=False,ncol=2)
    axs[0].invert_yaxis()
    save('stat_calibration_values',fig,d,'验证集温度缩放前后的Brier和ECE；单模态/完整模型为原生条件，八个缺失处理方法为七组合等权宏平均，范围在行标签注明。两类范围不得直接当作相同任务排名。温度只由validation拟合，未改变模型、原始主结果及0.5阈值分类。','paired_point')

def calibration_deltas(c):
    d=cal_selected(c);d=d[d.calibration.eq('calibrated_minus_uncalibrated')].copy()
    fig,axs=plt.subplots(1,2,figsize=(11.1,7.6),sharey=True,layout='constrained')
    for ax,metric in zip(axs,['Brier','ECE']):
        q=pd.DataFrame([row(d,model=z,metric=metric) for z in METHODS]);y=np.arange(len(METHODS))
        ci_segments(ax,y,q['mean'],q.ci95_low,q.ci95_high,'#0072B2')
        ax.axvline(0,color='0.5',ls=':');ax.grid(axis='x',alpha=.2)
        ax.set_yticks(y,[LABELS[z]+(' [macro7]' if z in MISS else '') for z in METHODS]);ax.set_xlabel('Calibrated − original '+metric+' (95% CI)')
    axs[0].invert_yaxis()
    save('stat_calibration_delta_ci',fig,d,'校准减未校准的配对差及患者级95% CI，负值表示Brier/ECE降低。温度保持validation拟合值固定，未重采样温度拟合过程；CI不包含该部分不确定性。ECE为非光滑分箱指标，percentile CI未必包含原始点估计。此图不另行追加显著性检验或校准选型。','paired_ci_forest')

def reliability(r):
    selections=[('weighted_fusion','complete','111'),('proposed','7comb','111'),('proposed_no_consistency','7comb','111'),('proposed','7comb','001'),('proposed','7comb','010'),('proposed','7comb','100')]
    frames=[];fig,axs=plt.subplots(2,3,figsize=(11,7.4),layout='constrained',sharex=True,sharey=True)
    for ax,(mod,suite,comb) in zip(axs.flat,selections):
        q=r[r.model.eq(mod)&r.suite.eq(suite)&r.requested_combination.eq(comb)].copy()
        if len(q)!=150:raise RuntimeError('Unexpected reliability bins')
        frames.append(q)
        ax.plot([0,1],[0,1],color='0.5',ls=':',lw=1)
        for typ,color,mark in [('uncalibrated','#D55E00','s'),('validation_temperature','#0072B2','o')]:
            z=q[q.calibration.eq(typ)]
            # Each seed is visible. Average bin locations are descriptive only;
            # no patient-level ensemble, inference or recalculation of metrics.
            for _,seed in z.groupby('seed'):
                nonempty=seed[seed.n.gt(0)].sort_values('bin')
                ax.plot(nonempty.mean_probability,nonempty.observed_rate,color=color,alpha=.16,lw=.65)
            grouped=z[z.n.gt(0)].groupby('bin')[['mean_probability','observed_rate']].mean()
            ax.plot(grouped.mean_probability,grouped.observed_rate,color=color,marker=mark,ms=3,lw=1.1,label='Original' if typ=='uncalibrated' else 'Validation T')
        ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.15)
        ax.set_xlabel(LABELS[mod]+' ['+comb+']\nMean predicted probability')
        ax.set_ylabel('Observed mortality')
    handles,labels=axs.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    save('stat_reliability_selected_conditions',fig,pd.concat(frames,ignore_index=True),'可靠性曲线：固定primary Weighted完整111、拟议模型与无一致性消融的完整111，以及拟议模型的三个单模态极端缺失条件。每条淡线对应一个seed，粗线为各非空分箱的等seed均值；空箱不画，不视为零。仅描述固定15个等宽箱，不能把五seed重复患者当成独立1255人，也不是概率ensemble。其余方法和组合的全部分箱保留在原始reliability_bins.csv。','reliability_curve')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only');args=parser.parse_args()
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.unicode_minus':False})
    sources=['statistics/metric_ci.csv','statistics/paired_comparisons.csv','statistics/statistics_manifest.json','calibration/calibration_ci.csv','calibration/calibration_ci_manifest.json','calibration/calibration_metrics.csv','calibration/reliability_bins.csv']
    if any(not (ROOT/'07_analysis'/s).is_file() for s in sources):raise RuntimeError('All statistical inputs must exist before figure generation')
    hashes={s:sha(ROOT/'07_analysis'/s) for s in sources}
    for f in ['statistics/statistics_manifest.json','calibration/calibration_ci_manifest.json']:
        if json.loads((ROOT/'07_analysis'/f).read_text(encoding='utf-8'))['status']!='COMPLETE':raise RuntimeError('Statistics incomplete')
    m=read_csv(sources[0]);p=read_csv(sources[1]);c=read_csv(sources[3]);r=read_csv(sources[-1])
    if not m.seeds.eq(5).all() or not m.admissions.eq(251).all():raise RuntimeError('Unexpected populations/seeds')
    tasks={'stat_full_and_unimodal':lambda:full_models(m),'stat_7comb_auprc':lambda:combination_matrix(m,'AUPRC'),'stat_7comb_brier':lambda:combination_matrix(m,'Brier'),'stat_macro7_paired_forest':lambda:paired_forest(p),'stat_calibration_values':lambda:calibration_values(c),'stat_calibration_delta_ci':lambda:calibration_deltas(c),'stat_reliability_selected_conditions':lambda:reliability(r)}
    for metric in ['AUPRC','Brier','RPD_AUPRC','RPD_AUROC']:
        tasks['stat_missing_rate_'+metric.lower()]=lambda metric=metric:rate_curves(m,metric)
    if args.only and args.only not in tasks:raise RuntimeError('Unknown figure '+args.only)
    for name,fn in tasks.items():
        if not args.only or name==args.only:fn()
    if any(sha(ROOT/'07_analysis'/s)!=h for s,h in hashes.items()):raise RuntimeError('Source changed during plotting')
    manifest={'status':'GENERATED_REQUIRES_VISUAL_REVIEW','step_scope':'U14 104-106 visualization only','source_sha256':hashes,'script_sha256':sha(__file__),'figures':ENTRIES,'figure_count':len(ENTRIES),'data_files_unchanged':True,'training':False,'model_selection':False,'new_statistical_tests':False,'notes':['AUPRC and Brier comparisons all use uncalibrated primary outputs unless explicitly labeled calibration.','No titles inside figures; captions live in this manifest.','All 8 missing methods, 7 combinations, 5 rates and fixed 5 seeds retained.','Each figure reproducible independently using --only in a fresh run directory; no existing files overwritten.']}
    dest=OUT/('stat_figure_manifest'+('_'+args.only if args.only else '')+'.json')
    if dest.exists():raise RuntimeError('Refusing existing figure manifest')
    dest.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('FIGURES_COMPLETE',len(ENTRIES),flush=True)

if __name__=='__main__':main()
