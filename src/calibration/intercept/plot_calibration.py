"""Q7 descriptive figures from frozen statistics only. No fitting or new bins."""
import os,sys,json,hashlib,shutil
from pathlib import Path
D=Path(r'C:\Users\bjyid\Desktop\Topic1_问题7_概率校准实验')
F=D/'figures';F.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(D/'runtime/matplotlib');os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from PIL import Image,ImageOps,ImageDraw
S=D/'statistics';COMBS=['001','010','100','011','101','110','111'];SEEDS=list(range(20260904,20260909))
LABELS={'001':'Labs','010':'ECG','100':'CXR','011':'ECG + Labs','101':'CXR + Labs','110':'CXR + ECG','111':'CXR + ECG + Labs'}
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00'];PHASES={'before':dict(ls='--',marker='o',alpha=.62),'after':dict(ls='-',marker='s',alpha=.95)}
SOURCES={};FIGURES=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
 p=Path(p);SOURCES[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def frame(name):
 p=S/name;SOURCES[str(p)]=sha(p);return pd.read_csv(p,dtype={'combination':str})
def save(fig,name,caption):
 for ext in ['png','pdf']:
  p=F/f'{name}.{ext}';assert not p.exists(),('no overwrite',str(p));fig.savefig(p,bbox_inches='tight',pad_inches=.16)
 plt.close(fig);FIGURES.append(dict(name=name,caption=caption,png=f'{name}.png',pdf=f'{name}.pdf'))
def baseaxis(ax,code,xlim=(0,1),ylim=(0,1)):
 ax.plot([0,1],[0,1],color='#777777',lw=.8,ls=':',zorder=0)
 ax.set_xlim(*xlim);ax.set_ylim(*ylim);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15,lw=.5)
 if xlim==(0,1):ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1])
 ax.text(0,1.06,code+'  '+LABELS[code],transform=ax.transAxes,ha='left',va='bottom',fontsize=11)
def curve(ax,g,color,stage):
 q=g.sort_values('bin');q=q[q.n>0]
 assert q.mean_pred.notna().all() and q.observed.notna().all()
 style=PHASES[stage];x=q.mean_pred.to_numpy();y=q.observed.to_numpy()
 ax.plot(x,y,color=color,lw=1.1,linestyle=style['ls'],alpha=style['alpha'],zorder=2)
 # Graphic warning only; this does not exclude data or alter any statistic.
 for sparse in [False,True]:
  take=(q.events<5).to_numpy()==sparse
  ax.scatter(x[take],y[take],s=20,marker=style['marker'],edgecolors=color,facecolors='none' if sparse else color,linewidths=.8,alpha=style['alpha'],zorder=3)
def overview(risk,cohort,seed=None):
 used=SEEDS if seed is None else [seed]
 fig,axes=plt.subplots(2,4,figsize=(12.8,7.4),sharex=False,sharey=False)
 fig.subplots_adjust(left=.075,right=.98,bottom=.13,top=.94,wspace=.32,hspace=.40)
 for ax,code in zip(axes.flat,COMBS):
  baseaxis(ax,code)
  for s in used:
   for stage in ['before','after']:
    q=risk[(risk.cohort==cohort)&(risk.seed==s)&(risk.combination==code)&(risk.phase==stage)]
    assert len(q)==15;curve(ax,q,COLORS[SEEDS.index(s)],stage)
 legend=axes.flat[7];legend.axis('off')
 handles=[Line2D([0],[0],color=COLORS[SEEDS.index(s)],lw=2,label=f'Seed {SEEDS.index(s)+1:02d} ({s})') for s in used]
 handles.extend([Line2D([0],[0],color='#333333',ls='--',marker='o',label='Before recalibration'),Line2D([0],[0],color='#333333',ls='-',marker='s',label='After: original bins reassigned'),Line2D([0],[0],color='#333333',marker='o',mfc='none',ls='',label='Open: fewer than 5 deaths'),Line2D([0],[0],color='#777777',ls=':',label='Perfect calibration')])
 legend.legend(handles=handles,loc='upper left',frameon=False,handlelength=2.1,labelspacing=.30,fontsize=8.5,borderaxespad=0)
 n=251 if cohort=='internal251' else 3503
 legend.text(.02,.03,f'n = {n:,} admissions per seed\nAll non-empty original 15 bins shown.\nEmpty bins remain in plot data.\nNo smoothing; small-bin estimates\nmay be unstable.',transform=legend.transAxes,fontsize=8.5,va='bottom',linespacing=1.2)
 fig.supxlabel('Mean predicted mortality probability',y=.065);fig.supylabel('Observed mortality proportion',x=.012)
 fig.text(.075,.018,'Mask order: CXR / ECG / Labs. Reassignment changes bin membership; lines connect descriptive bin summaries.',fontsize=9)
 name=f'{cohort}_overview_5seeds' if seed is None else f'{cohort}_seed{SEEDS.index(seed)+1:02d}_7masks'
 save(fig,name,f'{cohort}: original 15 equal-width probability bins, seven masks, '+('five seeds' if seed is None else f'seed {seed}')+'. Open markers have fewer than five deaths; no values were removed except empty bins with undefined means.')
def focus_curve(risk):
 q=risk[(risk.cohort=='supplementary3503')&(risk.seed==20260905)&(risk.combination=='111')]
 fig,axes=plt.subplots(1,2,figsize=(10.8,4.9));fig.subplots_adjust(left=.085,right=.98,bottom=.23,top=.88,wspace=.28)
 for ax,limit,name in zip(axes,[(0,1),(0,.15)],['a. Entire probability range','b. Detail: probabilities 0–15%']):
  baseaxis(ax,'111',limit,limit)
  for stage in ['before','after']:curve(ax,q[q.phase==stage],COLORS[1],stage)
  ax.text(0,1.15,name,transform=ax.transAxes,fontsize=11)
  ax.set_xlabel('Mean predicted probability');ax.set_ylabel('Observed mortality')
 original=q[(q.phase=='before')&(q.bin==0)].iloc[0];after=q[(q.phase=='after')&(q.bin==0)].iloc[0]
 assert int(original.n)==3369 and int(original.events)==140
 axes[1].annotate(f'Original first bin\nn={int(original.n):,}; deaths={int(original.events)}',xy=(original.mean_pred,original.observed),xytext=(.05,.115),arrowprops={'arrowstyle':'-','color':'#666666'},fontsize=9)
 axes[1].annotate(f'Reassigned first bin\nn={int(after.n):,}; deaths={int(after.events)}',xy=(after.mean_pred,after.observed),xytext=(.065,.025),arrowprops={'arrowstyle':'-','color':'#666666'},fontsize=9)
 handles=[Line2D([0],[0],color=COLORS[1],ls='--',marker='o',label='Before'),Line2D([0],[0],color=COLORS[1],ls='-',marker='s',label='After (bins reassigned)'),Line2D([0],[0],color=COLORS[1],marker='o',mfc='none',ls='',label='<5 deaths in bin')]
 fig.legend(handles=handles,loc='lower center',ncol=3,bbox_to_anchor=(.5,.055),frameon=False)
 fig.text(.085,.015,'Supplementary cohort, 3,503 admissions; seed02 (20260905), complete input. Right panel is a zoom, not a different cohort.',fontsize=9)
 save(fig,'supplementary3503_seed02_111_reassigned_curve','Complete-input calibration curves for seed02. After-recalibration bins are reassigned by the same original thresholds; these are not fixed patient groups. The left panel shows every non-empty bin and the right panel zooms into 0–15%.')
def fixed_group(fixed,ci):
 q=fixed[(fixed.cohort=='supplementary3503')&(fixed.seed==20260905)&(fixed.combination=='111')].sort_values('phase');assert len(q)==2 and set(q.n)=={3369} and set(q.events)=={140}
 fig,axes=plt.subplots(1,2,figsize=(10.6,4.9));fig.subplots_adjust(left=.08,right=.98,bottom=.18,top=.89,wspace=.27)
 plot=[]
 for ax,uncertainty,panel in zip(axes,['fixed_alpha','two_source'],['a. Fixed-alpha patient bootstrap','b. Calibration + evaluation bootstrap']):
  values=[];lo=[];hi=[]
  for stage,metric in [('before','MeanPred'),('after','MeanPred'),('before','Mortality')]:
   r=ci[(ci.uncertainty==uncertainty)&(ci.phase==stage)&(ci.metric==metric)].iloc[0];values.append(r.estimate);lo.append(r.ci95_low);hi.append(r.ci95_high);plot.append(dict(uncertainty=uncertainty,phase=stage,metric=metric,estimate=r.estimate,ci95_low=r.ci95_low,ci95_high=r.ci95_high,n=3369,events=140))
  x=np.arange(3);v=np.array(values)
  ax.bar(x,v,width=.58,color=['#0072B2','#009E73','#777777'],alpha=.8,zorder=2)
  for xx,lower,upper in zip(x,lo,hi):
   ax.plot([xx,xx],[lower,upper],color='black',lw=1.1,zorder=3)
   ax.plot([xx-.06,xx+.06],[lower,lower],color='black',lw=1.1,zorder=3)
   ax.plot([xx-.06,xx+.06],[upper,upper],color='black',lw=1.1,zorder=3)
  for xx,value,upper in zip(x,v,hi):ax.text(xx,upper+.004,f'{value:.2%}',ha='center',fontsize=10)
  ax.set_xticks(x,['Original\nmean prediction','Calibrated\nmean prediction','Observed\nmortality']);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,max(hi)*1.28);ax.set_ylabel('Mortality probability / proportion');ax.grid(axis='y',alpha=.2,zorder=0)
  ax.text(0,1.06,panel,transform=ax.transAxes,fontsize=11)
 fig.text(.08,.025,'Same original 3,369 admissions (140 deaths) in every bar; membership fixed before calibration. Error bars: 95% patient-cluster intervals.',fontsize=9)
 save(fig,'supplementary3503_seed02_fixed_original3369','Fixed original lowest-risk group: 3,369 admissions and 140 deaths, before and after intercept recalibration. Bars always contain the same patients/admissions. Left intervals condition on fitted alpha; right intervals include independent validation-calibration and evaluation patient resampling.')
 return pd.DataFrame(plot)
def contacts():
 for cohort in ['internal251','supplementary3503']:
  names=[f'{cohort}_overview_5seeds']+[f'{cohort}_seed{i:02d}_7masks' for i in range(1,6)]
  canvas=Image.new('RGB',(2000,1960),'white');draw=ImageDraw.Draw(canvas)
  for i,name in enumerate(names):
   im=Image.open(F/f'{name}.png').convert('RGB');im.thumbnail((980,610));x=(i%2)*1000+(1000-im.width)//2;y=(i//2)*650+35;canvas.paste(im,(x,y));draw.text(((i%2)*1000+12,(i//2)*650+8),name,fill='black')
  canvas.save(F/f'contact_{cohort}.png')
def main():
 complete=load(S/'RISK_BINS_COMPLETE.json');assert complete['status']=='PASS'
 for name,h in complete['outputs'].items():assert sha(S/name)==h
 risk=frame('risk_bins.csv');fixed=frame('fixed_original_lowrisk.csv');ci=frame('fixed_original_lowrisk_ci.csv');assert len(risk)==2100 and set(risk.phase)=={'before','after'}
 for cohort in ['internal251','supplementary3503']:
  overview(risk,cohort)
  for seed in SEEDS:overview(risk,cohort,seed)
 focus_curve(risk);fixeddata=fixed_group(fixed,ci)
 plotdir=F/'plotdata';plotdir.mkdir(exist_ok=True)
 for df,name in [(risk,'risk_bins_used.csv'),(fixeddata,'fixed_original3369_plotdata.csv')]:
  p=plotdir/name;assert not p.exists();df.to_csv(p,index=False,encoding='utf-8-sig')
 config=dict(source_sha256=SOURCES,script_sha256=sha(__file__),model_fits=0,recomputed_bins=False,smoothing=False,risk_bins='original equal-width 15 bins [k/15,(k+1)/15), last includes1',empty_bins='retained in CSV; no fabricated plot coordinates',sparse_marker='hollow when bin has fewer than5 deaths, visual flag only; no exclusion',seed_colors=dict(zip(SEEDS,COLORS)),phases=PHASES,dpi=300,formats=['PNG','vector PDF'],fixed_original_group='same original3369; no patient reassignment',figures=FIGURES)
 (F/'plot_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
 contacts();assert len(FIGURES)==14
 assert all(sha(p)==h for p,h in SOURCES.items())
 manifest=dict(status='COMPLETE_AWAITING_VISUAL_QA',figures=FIGURES,source_sha256=SOURCES,script_sha256=sha(__file__),files={p.relative_to(F).as_posix():sha(p) for p in F.rglob('*') if p.is_file()},model_fits=0,statistics_modified=False)
 p=F/'FIGURES_MANIFEST.json';assert not p.exists();p.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print('FIGURES_COMPLETE',len(FIGURES),flush=True)
if __name__=='__main__':main()