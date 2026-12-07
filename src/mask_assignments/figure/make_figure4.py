from pathlib import Path
import os,sys,json,csv,hashlib
W=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(W/'mplconfig')
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FormatStrFormatter
R=Path(__import__('os').environ['TOPIC1_P113_ROOT'])
inputs=[R/'statistics/fixed_mask_reproduction.csv',R/'statistics/mask_variability_summary.csv',R/'statistics/per_mask_mean_metrics.csv']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
fixed,summary,individual=[pd.read_csv(p) for p in inputs]
assert len(fixed)==len(summary)==15 and len(individual)==150
rates=np.array([.1,.3,.5,.7,.9]);xs=rates*100
counts=[350,1051,1752,2452,3153]
metrics=['AUPRC','AUROC','Brier']
blue='#245B7D';black='#252A2E';band='#E5E8EB';tick='#515B64';grid='#E9ECEF'
plt.rcParams.update({'font.family':'Arial','font.size':16,'axes.labelcolor':tick,'text.color':black,'axes.edgecolor':'#8B939B','xtick.color':tick,'ytick.color':tick,'axes.linewidth':1.0,'pdf.fonttype':42,'ps.fonttype':42,'svg.hashsalt':'p113_mask_sensitivity'})
fig=plt.figure(figsize=(11.52,7.2),dpi=120)
axes=[fig.add_axes([left,.265,.232,.415]) for left in [.080,.416,.752]]
fig.text(.08,.973,'Our model under changing mask assignments',fontsize=19,weight='bold',ha='left',va='top')
legend_orig=(Patch(facecolor=band,edgecolor='none'),Line2D([0],[0],color=black,marker='o',mfc='white',mec=black,lw=1.8,ms=6))
# An invisible errorbar supplies an accurate legend key; it contributes no plot data.
legend_mask=axes[0].errorbar([],[],yerr=[],fmt='s--',color=blue,lw=1.8,markersize=5.5,capsize=5,elinewidth=1.4)
fig.legend([legend_orig,legend_mask],['Original mask (20260904): mean and patient 95% CI','10 new masks (1001–1010): mean and observed min–max'],handler_map={tuple:HandlerTuple(ndivide=1)},loc='upper left',bbox_to_anchor=(.068,.915),fontsize=15.3,frameon=False,handlelength=2.6,handletextpad=.8,labelspacing=.65,borderaxespad=0)
limits=[(.24,.48),(.76,.93),(.039,.058)]
ticks=[[.25,.30,.35,.40,.45],[.78,.84,.90],[.040,.048,.056]]
plot_rows=[]
for j,(ax,metric) in enumerate(zip(axes,metrics)):
 f=fixed[fixed.metric.eq(metric)].sort_values('rate');s=summary[summary.metric.eq(metric)].sort_values('rate')
 assert np.array_equal(f.rate.to_numpy(),rates) and np.array_equal(s.rate.to_numpy(),rates)
 assert np.allclose(f.mean_5_models,s.original_fixed_mask_mean,atol=1e-15,rtol=0)
 # All plotted values are direct, full-precision recorded summaries.
 low=f.ci_low.to_numpy();high=f.ci_high.to_numpy();orig=f.mean_5_models.to_numpy();mean=s.mask_mean.to_numpy();vmin=s.mask_min.to_numpy();vmax=s.mask_max.to_numpy()
 for rate in rates:
  per=individual[individual.metric.eq(metric)&individual.rate.eq(rate)]
  assert len(per)==10
  row=s[s.rate.eq(rate)].iloc[0]
  assert np.isclose(per.mean_5_models.mean(),row.mask_mean,atol=1e-15,rtol=0)
  assert np.isclose(per.mean_5_models.min(),row.mask_min,atol=1e-15,rtol=0)
  assert np.isclose(per.mean_5_models.max(),row.mask_max,atol=1e-15,rtol=0)
 ax.fill_between(xs,low,high,color=band,lw=0,zorder=1)
 ax.errorbar(xs,mean,yerr=np.vstack([mean-vmin,vmax-mean]),fmt='s',linestyle=(0,(4,2.3)),color=blue,lw=2.0,markersize=6.2,mec=blue,mfc=blue,elinewidth=1.35,capsize=4.3,capthick=1.35,zorder=3)
 ax.plot(xs,orig,color=black,marker='o',mfc='white',mec=black,mew=1.6,markersize=6.7,lw=1.9,zorder=4)
 ax.set_xlim(6,94);ax.set_ylim(limits[j]);ax.set_yticks(ticks[j]);ax.set_xticks(xs)
 ax.set_xticklabels(['10','30','50','70','90'])
 ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f' if metric=='Brier' else '%.2f'))
 ax.tick_params(axis='both',labelsize=15.5,length=3.8,pad=6)
 ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y',color=grid,lw=.75,zorder=0);ax.set_axisbelow(True)
 ax.set_title(f'{chr(97+j)}  {metric} '+('↓' if metric=='Brier' else '↑'),loc='left',fontsize=18,weight='bold',pad=37)
 ax.text(0,1.045,f'Scale: {limits[j][0]:.3f}–{limits[j][1]:.3f}' if metric=='Brier' else f'Scale: {limits[j][0]:.2f}–{limits[j][1]:.2f}',transform=ax.transAxes,ha='left',va='bottom',fontsize=13.7,color='#6D7882')
 for x,n in zip(xs,counts):ax.text(x,-.185,f'{n:,}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=14.5,color='#67737E')
 ax.text(.5,-.285,'Affected admissions (n)',transform=ax.transAxes,ha='center',va='top',fontsize=14.3,color='#67737E')
 for k,rate in enumerate(rates):
  assert limits[j][0]<min(low[k],vmin[k]) and limits[j][1]>max(high[k],vmax[k]),'Clipped interval'
  plot_rows.append({'metric':metric,'rate':float(rate),'affected_admissions':counts[k],'original_mask_seed':20260904,'original_mean':float(orig[k]),'original_patient_ci_low':float(low[k]),'original_patient_ci_high':float(high[k]),'new_mask_mean':float(mean[k]),'new_mask_min':float(vmin[k]),'new_mask_max':float(vmax[k]),'new_mask_seed_count':10,'mean_models_per_mask':5})
fig.text(.535,.070,'Affected-admission fraction (%)',ha='center',va='center',fontsize=17)

fig.canvas.draw()
# Editable SVG preserves text; Word SVG uses paths for stable font rendering.
plt.rcParams['svg.fonttype']='none';fig.savefig(W/'figure4_editable.svg',facecolor='white')
plt.rcParams['svg.fonttype']='path';fig.savefig(W/'figure4_word.svg',facecolor='white')
fig.savefig(W/'figure4.pdf',facecolor='white')
fig.savefig(W/'figure4.png',dpi=400,facecolor='white')
fig.savefig(W/'figure4_preview.png',dpi=120,facecolor='white')
fig.savefig(W/'figure4_word_size.png',dpi=120/2,facecolor='white')
with (W/'figure4_plot_data.csv').open('w',encoding='utf-8-sig',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=list(plot_rows[0]));wr.writeheader();wr.writerows(plot_rows)
(W/'figure4_plot_data.json').write_text(json.dumps(plot_rows,ensure_ascii=False,indent=2),encoding='utf-8')
manifest={'purpose':'P1-13 Figure 4 scientific replot','software':{'matplotlib':matplotlib.__version__,'numpy':np.__version__,'pandas':pd.__version__},'sources':{str(p):sha(p)for p in inputs},'outputs':{},'semantics':{'original_line':'original mask 20260904; mean of 5 individually scored frozen fits','gray_band':'original 95% patient-cluster bootstrap CI, fixed mask and fixed fits','blue_dashed_squares':'mean across 10 mask-seed means (1001–1010)','blue_capped_bars':'observed min–max across 10 mask-seed means; not a CI','each_metric':'computed on all 3503 admissions after row-wise prediction assignment, then averaged across 5 models','metric_macroaverage':False,'x_positions_shifted':False,'values_modified':False,'all_original_points_and_CIs_preserved':True,'panels':'3 horizontal, AUPRC/AUROC/Brier','y_limits':limits,'counts_shown_in_every_panel':counts,'native_inches':[11.52,7.2],'intended_word_inches':[5.76,3.6]}}
for name in ['figure4_editable.svg','figure4_word.svg','figure4.pdf','figure4.png','figure4_plot_data.csv','figure4_plot_data.json','make_figure4.py']:manifest['outputs'][name]=sha(W/name)
(W/'figure4_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('Figure 4 generated with 15 original and 15 new mean/range points; all sources checked.')
