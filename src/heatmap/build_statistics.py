from pathlib import Path
import os,json,hashlib,shutil
B=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT']);O=B/'figures/revision_20261008c';W=B/'_work/figure_spacing_20261008c';R=B/'_work/seminar_revision_20261007'
os.environ['MPLCONFIGDIR']=str(W/'mplconfig')
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import pymupdf as fitz
plt.rcParams.update({'font.family':'Arial','font.size':8.2,'axes.labelsize':8.5,'axes.titlesize':9,'axes.titleweight':'bold','axes.linewidth':.55,'axes.edgecolor':'#7C858D','text.color':'#26313B','axes.labelcolor':'#26313B','xtick.color':'#46535F','ytick.color':'#46535F','xtick.labelsize':8,'ytick.labelsize':8,'xtick.major.size':2.7,'ytick.major.size':2.7,'xtick.major.width':.55,'ytick.major.width':.55,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','lines.linewidth':1.0})
BLUE='#24587B';TEAL='#697681';OCHRE='#929A9F';PURPLE='#697681';INK='#26313B';GREY='#73818D'
methods=['proposed','combination_specific','medfuse_style','drfuse_style','zerofill_concat','zerofill_transformer','zerofill_weighted']
labels=['Our model','Separate models','MedFuse (adapted)','DrFuse (adapted)','Zero-filled\nconcatenation','Zero-filled\nTransformer','Zero-filled\nweighted fusion']
colours=[BLUE,'#555F68','#788087','#555F68','#788087','#788087','#555F68'];markers=['o','s','^','D','v','P','X']
conds=['combination_'+s for s in ['001','010','100','011','101','110','111']]
clabels=['Labs','ECG','CXR','ECG +\nLabs','CXR +\nLabs','CXR +\nECG','CXR +\nECG +\nLabs']
src=R/'evidence/metrics_mean_and_patient_ci.csv';orig=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/supplementary_validation_cxr_early_v1/results/metrics_mean_and_patient_ci.csv')
assert src.read_bytes()==orig.read_bytes()
df=pd.read_csv(src);captions={};sources=[src,orig]
def row(m,c,k):
 a=df[(df.method==m)&(df.condition==c)&(df.metric==k)];assert len(a)==1,(m,c,k);return a.iloc[0]
def tidy(ax):
 ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',color='#E9EDF0',linewidth=.45)
def save(fig,name):
 for ext in ['svg','pdf']:fig.savefig(O/(name+'.'+ext))
 with matplotlib.rc_context({'svg.fonttype':'path'}):fig.savefig(O/'word_vectors'/(name+'.svg'))
 with fitz.open(O/(name+'.pdf')) as d:
  p=d[0];p.get_pixmap(dpi=600,alpha=False).save(O/(name+'.png'));p.get_pixmap(dpi=225,alpha=False).pil_save(O/(name+'_preview.jpg'),quality=94)
 plt.close(fig)
def fig3():
 fig=plt.figure(figsize=(5.76,6.6));a=fig.add_axes([.115,.66,.856,.25]);b=fig.add_axes([.30,.159,.672,.352]);x=np.array([0,1,2,3.6,4.6,5.6,7.25]);rows=[row('proposed',c,'AUPRC') for c in conds];v=np.array([r.mean_5_seeds for r in rows]);lo=np.array([r.ci_low for r in rows]);hi=np.array([r.ci_high for r in rows])
 a.axvspan(6.72,7.8,color='#F1F3F5',zorder=0);a.errorbar(x,v,yerr=[v-lo,hi-v],fmt='o',ms=4.3,mfc='white',mec=BLUE,mew=1.1,color=BLUE,capsize=3,elinewidth=.95,zorder=4);a.set(xlim=(-.6,7.86),ylim=(0,.60),ylabel='AUPRC',xticks=x,xticklabels=clabels,yticks=np.arange(0,.51,.1));tidy(a)
 a.axhline(207/3503,color=GREY,lw=.8,ls=(0,(3,2)));a.text(-.42,.067,'Event rate: 5.91%',color=GREY,fontsize=7.5,va='bottom')
 for xx,yy,upper in zip(x,v,hi):a.text(xx,upper+.015,f'{yy:.4f}',ha='center',fontsize=7.8,color=BLUE)
 for center,title in [(1,'Single modality'),(4.6,'Two modalities'),(7.25,'Complete')]:a.text(center,.565,title,ha='center',fontsize=7.8,color=INK)
 fig.text(.025,.96,'a',fontsize=11,weight='bold');fig.text(.115,.96,'Our model across seven available-input combinations',fontsize=9.2,weight='bold')
 fig.text(.025,.561,'b',fontsize=11,weight='bold');fig.text(.115,.561,'AUPRC across methods and available inputs',fontsize=9.2,weight='bold')
 vals=np.array([[row(m,c,'AUPRC').mean_5_seeds for c in conds] for m in methods]);cmap=LinearSegmentedColormap.from_list('paperblue',['#F6F8FA','#CBDCE5','#7DA4BC','#24587B'])
 im=b.pcolormesh(np.arange(-.5,7.5),np.arange(-.5,7.5),vals,cmap=cmap,vmin=0,vmax=.5,shading='flat',rasterized=False);b.set_xlim(-.5,6.5);b.set_ylim(6.5,-.5);b.set_xticks(range(7),clabels);b.set_yticks(range(7),labels);b.tick_params(axis='both',length=0,pad=6);b.get_yticklabels()[0].set_weight('bold');b.get_yticklabels()[0].set_color(BLUE)
 for i in range(7):
  for j in range(7):b.text(j,i,f'{vals[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white' if vals[i,j]>.34 else INK,weight='bold' if i==0 else 'normal')
 b.set_xticks(np.arange(-.5,7,1),minor=True);b.set_yticks(np.arange(-.5,7,1),minor=True);b.grid(which='minor',color='white',linewidth=1.1);b.tick_params(which='minor',length=0)
 for sp in b.spines.values():sp.set_visible(False)
 from matplotlib.patches import Rectangle
 b.add_patch(Rectangle((-.5,-.5),7,1,fill=False,edgecolor=BLUE,lw=.9));b.add_patch(Rectangle((5.5,-.5),1,7,fill=False,edgecolor='#7D8B95',lw=.7))
 cb=fig.colorbar(im,cax=fig.add_axes([.59,.036,.32,.016]),orientation='horizontal',ticks=[0,.25,.5]);cb.ax.tick_params(labelsize=7,length=2,pad=2);cb.outline.set_linewidth(.4);cb.solids.set_rasterized(False);cb.solids.set_edgecolor('face');fig.text(.45,.036,'AUPRC',fontsize=8)
 pd.DataFrame([dict(method=m,condition=c,**{k:row(m,c,'AUPRC')[k] for k in ['mean_5_seeds','ci_low','ci_high']}) for m in methods for c in conds]).to_csv(O/'fig3_source_data.csv',index=False)
 save(fig,'fig3_combinations')
 captions['fig3_combinations']='Figure 3. Seven available-input combinations in supplementary validation (3,295 patients; 3,503 admissions). (a) Our model: five-seed mean AUPRC and 95% patient-cluster bootstrap confidence intervals (2,000 replicates), with the 5.91% event-rate reference. Points are not connected because inputs are categorical. (b) Five-seed mean AUPRC for seven methods; darker cells indicate higher AUPRC. Within each seed, our model uses one checkpoint across all seven tasks. Separate models fits one model per input combination; adapted identifies the study implementations of MedFuse and DrFuse. CXR, chest radiograph; ECG, electrocardiogram; Labs, laboratory tests.'
def fig4():
 fig,axs=plt.subplots(1,3,figsize=(5.76,3.6));fig.subplots_adjust(left=.088,right=.975,top=.73,bottom=.41,wspace=.40);rates=[.1,.3,.5,.7,.9];counts=[350,1051,1752,2452,3153];records=[]
 for ax,k,ylim,ticks,letter in zip(axs,['AUPRC','AUROC','Brier'],[(.27,.47),(.76,.93),(.039,.058)],[np.arange(.3,.46,.05),[.78,.84,.90],[.04,.048,.056]],'abc'):
  rr=[row('proposed',f'rate_{r:.1f}',k) for r in rates];v=np.array([t.mean_5_seeds for t in rr]);lo=np.array([t.ci_low for t in rr]);hi=np.array([t.ci_high for t in rr]);xx=np.array(rates)*100
  ax.fill_between(xx,lo,hi,color=BLUE,alpha=.13,lw=0);ax.plot(xx,v,'o-',color=BLUE,ms=3.7,mfc='white',mew=.95);ax.set(xticks=xx,xticklabels=['10','30','50','70','90'],ylim=ylim,yticks=ticks,xlim=(8,92));tidy(ax)
  ax.text(-.01,1.28,letter+'  '+k+(' ↓' if k=='Brier' else ' ↑'),transform=ax.transAxes,fontsize=9.4,weight='bold');ax.text(-.01,1.10,f'Scale: {ylim[0]:g}–{ylim[1]:g}',transform=ax.transAxes,fontsize=8,color=GREY)
  ax.text(.5,-.56,'Affected admissions (n)',transform=ax.transAxes,ha='center',fontsize=8,color=GREY)
  for x,n in zip(xx,counts):ax.text(x,-.32,str(n),transform=ax.get_xaxis_transform(),ha='center',fontsize=7.8,color=GREY)
  records.extend([dict(metric=k,affected_fraction=r,affected_admissions=n,mean=t.mean_5_seeds,ci_low=t.ci_low,ci_high=t.ci_high) for r,n,t in zip(rates,counts,rr)])
 fig.text(.108,.98,'Our model under increasing input removal',fontsize=10,weight='bold',va='top');fig.text(.53,.128,'Admissions with at least one masked modality (%)',ha='center',fontsize=8.6);fig.text(.53,.046,'n = affected admissions; shaded bands = 95% confidence intervals',ha='center',fontsize=8,color=GREY)
 pd.DataFrame(records).to_csv(O/'fig4_source_data.csv',index=False);save(fig,'fig4_missingness')
 captions['fig4_missingness']='Figure 4. The affected-admission fraction is not an independent deletion probability for each modality. Each panel shows our model’s five-seed mean and 95% patient-cluster bootstrap interval (2,000 replicates; 3,295 patients; 3,503 admissions). Counts beneath every panel give the admissions with at least one masked modality. Each metric uses the displayed vertical scale; slope magnitudes are not directly comparable. Higher AUPRC/AUROC and lower Brier are preferable.'
def fig5():
 fig,ax=plt.subplots(figsize=(5.76,4.0));fig.subplots_adjust(left=.13,right=.975,top=.87,bottom=.14);tidy(ax);ax.set(xlim=(.031,.177),ylim=(.242,.381),xlabel='Brier score (lower is better)',ylabel='AUPRC (higher is better)',xticks=[.04,.08,.12,.16],yticks=[.25,.28,.31,.34,.37])
 positions=[(.072,.370),(.038,.251),(.057,.269),(.072,.337),(.108,.322),(.085,.286),(.145,.370)];align=['left','left','left','left','left','left','center'];recs=[]
 for i,m in enumerate(methods):
  ap=row(m,'macro6_missing','AUPRC');br=row(m,'macro6_missing','Brier');x,y=br.mean_5_seeds,ap.mean_5_seeds
  if i in [0,1,6]:ax.errorbar(x,y,xerr=[[x-br.ci_low],[br.ci_high-x]],yerr=[[y-ap.ci_low],[ap.ci_high-y]],fmt='none',ecolor=colours[i],elinewidth=.85,capsize=3,alpha=.7,zorder=2)
  ax.plot(x,y,marker=markers[i],ms=5.4 if i==0 else 4.8,mfc=colours[i] if i==0 else 'white',mec=colours[i],mew=1.1,ls='none',zorder=5)
  label=labels[i]+('\n1 model/seed' if i==0 else '\n7 models/seed' if i==1 else '')
  if i==6:label='Zero-filled weighted fusion'
  ax.annotate(label,(x,y),xytext=positions[i],ha=align[i],va='center',fontsize=8.1,color=colours[i],weight='bold' if i==0 else 'normal',arrowprops={'arrowstyle':'-','lw':.6,'color':colours[i],'shrinkA':4,'shrinkB':5,'connectionstyle':'arc3,rad=0'},bbox={'boxstyle':'square,pad=0.16','fc':'white','ec':'none','alpha':.96},zorder=7)
  recs.append(dict(method=m,AUPRC=y,AUPRC_ci_low=ap.ci_low,AUPRC_ci_high=ap.ci_high,Brier=x,Brier_ci_low=br.ci_low,Brier_ci_high=br.ci_high,intervals_shown=i in [0,1,6]))
 fig.text(.13,.948,'Six incomplete input combinations',fontsize=10,weight='bold');fig.text(.13,.90,'Five-seed means; key comparators shown with 95% CIs',fontsize=8.3,color=GREY)
 pd.DataFrame(recs).to_csv(O/'fig5_source_data.csv',index=False);save(fig,'fig5_tradeoff')
 captions['fig5_tradeoff']='Figure 5. Ranking performance, probability error, and model inventory across seven methods. Each point is the five-seed mean of the equally weighted metrics over six incomplete input combinations. Vertical AUPRC and horizontal Brier bars are marginal 95% patient-cluster bootstrap confidence intervals for our model, Separate models, and zero-filled weighted fusion (2,000 replicates; 3,295 patients; 3,503 admissions). Our model uses one fusion checkpoint per seed; Separate models uses seven. All means are plotted at their recorded coordinates without displacement. Higher AUPRC and lower Brier are preferable; proximity of point estimates does not establish a ranking advantage.'
def fig6():
 comp=pd.read_csv(R/'capacity/training_comparison.csv');sources.append(R/'capacity/training_comparison.csv');allrows=[]
 for c in ['current','lightweight']:
  for i in range(1,6):
   p=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/mainline_retrain_v2/06_runs/proposed_runs')/f'proposed_seed{i:02d}/history.json' if c=='current' else R/f'capacity/seed{i:02d}/history.json';sources.append(p);h=json.loads(p.read_text());seed=20260903+i;summary=comp[(comp.capacity==c)&(comp.seed==seed)].iloc[0]
   assert len(h)==summary.final_epoch
   best=next(a for a in h if a['epoch']==summary.best_epoch);assert abs(best['selection']['AUPRC']-summary.best_val_AUPRC)<1e-10;assert abs(best['selection']['loss']-summary.best_val_loss)<1e-10
   for a in h:allrows.append({'capacity':c,'seed':seed,'seed_label':f'S{i}','epoch':a['epoch'],'validation_macro_AUPRC':a['selection']['AUPRC'],'validation_loss':a['selection']['loss'],'training_objective':a['train_loss'],'selected_epoch':a['epoch']==summary.best_epoch})
 hist=pd.DataFrame(allrows);hist.to_csv(O/'fig6_training_source_data.csv',index=False)
 fig,axs=plt.subplots(2,1,figsize=(5.76,5.9));fig.subplots_adjust(left=.135,right=.975,top=.80,bottom=.21,hspace=.48);styles=['-',(0,(4,2)),(0,(1,1.5)),(0,(5,1.5,1,1.5)),(0,(3,1,1,1,1,1))];marks=['o','s','^','D','v']
 for ax,k,letter,ylab in zip(axs,['validation_macro_AUPRC','validation_loss'],'ab',['Validation macro-AUPRC','Validation classification loss']):
  for c,col in [('current',BLUE),('lightweight',OCHRE)]:
   for i in range(5):
    h=hist[(hist.capacity==c)&(hist.seed==20260904+i)];ax.plot(h.epoch,h[k],color=col,ls=styles[i],lw=.85,alpha=.88,marker=marks[i],markevery=4,ms=2.4,mfc='white',mec=col,mew=.55);sel=h[h.selected_epoch];ax.plot(sel.epoch,sel[k],marker=marks[i],ms=5,ls='none',mfc=col,mec='white',mew=.5,zorder=5)
  tidy(ax);ax.set_xlim(.5,18.5);ax.set_xticks([1,3,6,9,12,15,18]);ax.set_ylabel(ylab);ax.text(-.135,1.045,letter,transform=ax.transAxes,fontsize=11,weight='bold');ax.set_xlabel('Epoch')
 axs[0].set_ylim(.28,.51);axs[0].set_yticks([.3,.35,.4,.45,.5]);axs[1].set_ylim(.28,.57);axs[1].set_yticks([.3,.4,.5])
 fig.text(.135,.97,'Validation trajectories across model capacities',fontsize=10,weight='bold')
 fig.legend([Line2D([],[],color=BLUE,lw=1.5),Line2D([],[],color=OCHRE,lw=1.5)],['Current model · 585,729 trainable parameters','Lightweight model · 193,857 trainable parameters'],loc='upper left',bbox_to_anchor=(.12,.945),frameon=False,fontsize=9,handlelength=2)
 fig.legend([Line2D([],[],color=GREY,ls=styles[i],marker=marks[i],mfc='white',lw=.9,ms=4) for i in range(5)],[f'S{i+1}' for i in range(5)],loc='lower center',bbox_to_anchor=(.55,.025),ncol=5,frameon=False,columnspacing=1.5,handlelength=2.4,fontsize=8)
 fig.text(.135,.079,'Large filled markers: checkpoint selected by validation macro-AUPRC.',fontsize=8,color=GREY)
 save(fig,'fig6_training')
 captions['fig6_training']='Figure 6. Capacity comparison using recorded validation trajectories. (a) Equal-weight macro-AUPRC over all seven input combinations. (b) The corresponding mean validation classification loss. Colours distinguish the current and lightweight models; line styles and marker shapes identify the five paired seeds (S1–S5: 20260904–20260908). Large filled markers in both panels indicate epochs selected by validation macro-AUPRC, not minimum loss: current, 1/1/1/1/2; lightweight, 2/1/1/3/2. Every recorded epoch is plotted without smoothing or extrapolation. Runs share the same 5,416 training and 418 validation admissions and end at their actual early-stopping epochs. Full epoch-level metrics, including training objectives, accompany the figure.'
def figs1():
 p=B/'figures/refined_20260924_manuscript/fig6/per_bin_data.csv';sources.append(p);bins=pd.read_csv(p);bins.to_csv(O/'figS1_all_methods_bin_data.csv',index=False);ours=bins[bins.method=='proposed'];assert len(ours)==225;cs=['combination_111','combination_110','combination_010'];titles=['CXR + ECG + Labs','CXR + ECG','ECG only'];seedcols=['#16364D','#356581','#59849D','#7E9BAE','#A2B6C3'];marks=['o','s','^','D','v'];styles=['-',(0,(4,2)),(0,(1,1.5)),(0,(5,1.5,1,1.5)),(0,(3,1,1,1,1,1))]
 fig,axs=plt.subplots(1,3,figsize=(5.76,3.55),sharex=True,sharey=True);fig.subplots_adjust(left=.12,right=.985,top=.73,bottom=.30,wspace=.24)
 for ax,c,t,letter in zip(axs,cs,titles,'abc'):
  for i in range(5):
   h=ours[(ours.condition==c)&(ours.seed==20260904+i)].sort_values('bin');assert h['count'].sum()==3503;h=h[h['count']>0];ax.plot(h.mean_probability,h.observed_mortality,marker=marks[i],color=seedcols[i],ms=2.5,mfc='white',mew=.65,lw=.75,ls=styles[i],alpha=.88)
  ax.plot([0,1],[0,1],color='#9EA8B1',ls=(0,(3,3)),lw=.65,zorder=0);ax.set(xlim=(-.02,1.02),ylim=(-.02,1.04),xticks=[0,.5,1],yticks=[0,.5,1]);tidy(ax);ax.set_aspect('equal');ax.set_title(t,fontsize=8.4,pad=10);ax.text(.0,1.24,letter,transform=ax.transAxes,fontsize=10.5,weight='bold')
 axs[0].set_ylabel('Observed mortality');fig.text(.56,.18,'Mean predicted mortality probability',ha='center',fontsize=8.4);fig.text(.12,.95,'Our model: seed-specific reliability',fontsize=10,weight='bold');fig.text(.12,.86,'15 equal-width bins; empty bins omitted; seeds kept separate',fontsize=8,color=GREY)
 fig.legend([Line2D([],[],color=seedcols[i],marker=marks[i],ls=styles[i],lw=.9,ms=3,mfc='white') for i in range(5)],[f'S{i+1}' for i in range(5)],loc='lower center',bbox_to_anchor=(.55,.028),ncol=5,frameon=False,handlelength=2,columnspacing=1.8,fontsize=8)
 save(fig,'figS1_calibration')
 captions['figS1_calibration']='Figure S1. Seed-specific reliability of our model under three input conditions. Each curve uses the same 3,503 admissions from 3,295 patients and 15 equal-width probability bins. S1–S5 correspond to seeds 20260904–20260908. Points show each occupied bin’s mean predicted probability and observed mortality proportion; empty bins are omitted without imputation. The diagonal indicates ideal calibration. Seeds are not pooled, and sparse high-probability bins may be unstable. Counts for every bin, including zeros, and the full corresponding Separate models and zero-filled weighted-fusion data are provided in figS1_all_methods_bin_data.csv.'
if __name__=='__main__':
 for fn in [fig3,fig4]:fn();print('BUILT',fn.__name__,flush=True)
 (O/'statistical_captions.json').write_text(json.dumps(captions,ensure_ascii=False,indent=2),encoding='utf-8')
 (O/'statistics_source_manifest.json').write_text(json.dumps([{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources],ensure_ascii=False,indent=2),encoding='utf-8')
