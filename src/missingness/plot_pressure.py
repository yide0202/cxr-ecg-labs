"""Word-readable presentation only; no recomputation, no training, no statistic changes."""
from pathlib import Path
import os,json,hashlib
D=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(D/'runtime/mpl')
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
assert (D/'PRESSURE_COMPLETE.json').exists(),'Wait for scientific statistics completion'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
src=D/'statistics/Table_A35_each_allocation.csv';varsrc=D/'statistics/Table_A35_mask_variability.csv'
s=pd.read_csv(src);v=pd.read_csv(varsrc)
models=['proposed','combination_specific','drfuse_restored','w1','w2','flex_restored']
labels=['Our model','Separate models','DrFuse restored','W1 available-slot','W2 missing-trained','Flex-MoE restored']
plt.rcParams.update({'font.size':10,'axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
outputs={}
for mode in ['new_masks','original_fixed_mask']:
 for metric in ['AUPRC','AUROC','Brier']:
  fig,ax=plt.subplots(figsize=(6.4,4.0));colors=plt.get_cmap('tab10').colors
  for i,(model,label) in enumerate(zip(models,labels)):
   if mode=='new_masks':
    r=v[(v.model==model)&(v.metric==metric)].sort_values('rate');mean=r.mask_mean;lo=r.mask_min;hi=r.mask_max
   else:
    r=s[(s.model==model)&(s.metric==metric)&(s.mask_seed==20260904)].sort_values('rate');mean=r['mean'];lo=r.ci95_low;hi=r.ci95_high
   x=r.rate.to_numpy()*100;ax.plot(x,mean.to_numpy(),marker='o',lw=1.4,ms=4,color=colors[i],label=label);ax.fill_between(x,lo.to_numpy(),hi.to_numpy(),color=colors[i],alpha=.10)
  ax.set(xlabel='Admissions with missing modalities (%)',ylabel=metric,xticks=[10,30,50,70,90])
  ax.set_title('Ten saved allocations: mean and observed min-max\nShaded range is not a confidence interval' if mode=='new_masks' else 'Original saved allocation\nShading: patient-cluster 95% confidence interval')
  ax.grid(alpha=.2);handles,text=ax.get_legend_handles_labels();fig.legend(handles,text,loc='lower center',bbox_to_anchor=(.5,.01),ncol=2,frameon=False,columnspacing=1.4,handlelength=2)
  fig.subplots_adjust(left=.13,right=.98,top=.82,bottom=.32)
  for ext in ['png','pdf']:
   p=D/f'figures/pressure_{mode}_{metric}_doc.{ext}';assert not p.exists(),'Preserve existing presentation files';fig.savefig(p);outputs[str(p.relative_to(D))]=sha(p)
  plt.close(fig)
with (D/'figures/DOC_FIGURE_MANIFEST.json').open('x',encoding='utf-8') as f:json.dump({'status':'COMPLETE','size_inches':[6.4,4.0],'min_font_pt':9,'source_each_allocation_sha256':sha(src),'source_mask_variability_sha256':sha(varsrc),'code_sha256':sha(__file__),'statistics_unchanged':True,'outputs':outputs},f,indent=2)
print('DOC_FIGURES_COMPLETE',len(outputs))