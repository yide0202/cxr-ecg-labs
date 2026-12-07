from pathlib import Path
import os, json, hashlib
W=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/_work/p105_p106_revision_20261102')
O=W/'figures'; O.mkdir(exist_ok=True)
for d in ['mplconfig','word_vectors']:(O/d).mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(O/'mplconfig')
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def average_precision_score(y,p):
 y=np.asarray(y);p=np.asarray(p); ix=np.argsort(-p,kind='stable');y=y[ix];p=p[ix]
 end=np.r_[np.flatnonzero(np.diff(p)!=0),len(p)-1];tp=np.cumsum(y)[end];fp=(end+1)-tp
 recall=tp/y.sum();precision=tp/(tp+fp)
 return float(np.sum(np.diff(np.r_[0.,recall])*precision))
def brier_score_loss(y,p):return float(np.mean((np.asarray(y)-np.asarray(p))**2))
B=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'])
S=Path(__import__('os').environ['TOPIC1_P105_P106_ROOT'])
plt.rcParams.update({'font.family':'Arial','font.size':8.2,'text.color':'#26313B','axes.labelcolor':'#26313B','axes.edgecolor':'#7C858D','axes.linewidth':.55,'xtick.color':'#46535F','ytick.color':'#46535F','xtick.labelsize':8,'ytick.labelsize':8,'xtick.major.size':2.7,'ytick.major.size':2.7,'xtick.major.width':.55,'ytick.major.width':.55,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
checks={}; source_manifest=[]
def source(p):
 p=Path(p); source_manifest.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size});return p
def txt(fig,x,y,s,**kw):
 fw,fh=fig.get_size_inches()*72
 return fig.text(x/fw,1-y/fh,s,va='top',**kw)
def axrect(fig,x,y,w,h):
 fw,fh=fig.get_size_inches()*72
 return fig.add_axes([x/fw,1-(y+h)/fh,w/fw,h/fh])
def drawmark(fig,x,y,marker,col,filled,sz=4.6):
 fw,fh=fig.get_size_inches()*72
 a=Line2D([x/fw],[1-y/fh],transform=fig.transFigure,marker=marker,ms=sz,ls='none',mfc=col if filled else 'white',mec=col,mew=.9)
 fig.add_artist(a);return a
def export(fig,name):
 fig.canvas.draw();r=fig.canvas.get_renderer();texts=[t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
 outside=[]; collisions=[]
 for i,t in enumerate(texts):
  b=t.get_window_extent(r)
  if b.width<.01 or b.height<.01:continue
  if b.x0<-.1 or b.y0<-.1 or b.x1>fig.bbox.width+.1 or b.y1>fig.bbox.height+.1:outside.append(t.get_text())
  for u in texts[i+1:]:
   q=u.get_window_extent(r)
   if b.overlaps(q):collisions.append([t.get_text(),u.get_text()])
 assert not outside,(name,'outside',outside)
 assert not collisions,(name,'text collisions',collisions)
 fig.savefig(O/(name+'.svg'))
 with plt.rc_context({'svg.fonttype':'path'}):fig.savefig(O/'word_vectors'/(name+'.svg'))
 fig.savefig(O/(name+'.pdf'))
 fig.savefig(O/(name+'.png'),dpi=600)
 fig.savefig(O/(name+'_preview.png'),dpi=200)
 checks[name].update(text_overlaps=collisions,text_outside_canvas=outside,canvas_in=fig.get_size_inches().tolist(),png_dpi=600,svg_editable=True,word_svg_outlined=True)
 plt.close(fig)

src5=source(B/'figures/revision_20261015/fig5_source_data.csv')
D5=pd.read_csv(src5,float_precision='round_trip')
P={p['method']:p for p in json.loads(source(B/'figures/revision_20261010/palette.json').read_text())['methods']}
sm=source(S/'p105_mlp/evaluation/statistics/metrics_mean_sd_patient_ci.csv')
m=pd.read_csv(sm,float_precision='round_trip');m=m[(m.method=='shared_mask_mlp')&(m.condition=='macro6_incomplete')].set_index('metric')
assert len(m)==2 and (m.model_seeds==5).all() and (m.patient_bootstrap==2000).all()
new={'method':'shared_mask_mlp','AUPRC':m.loc['AUPRC','mean'],'AUPRC_ci_low':m.loc['AUPRC','ci_low'],'AUPRC_ci_high':m.loc['AUPRC','ci_high'],'Brier':m.loc['Brier','mean'],'Brier_ci_low':m.loc['Brier','ci_low'],'Brier_ci_high':m.loc['Brier','ci_high'],'intervals_shown':True}
old5=D5.copy(deep=True)
D5=pd.concat([D5,pd.DataFrame([new])],ignore_index=True)
pd.testing.assert_frame_equal(D5.iloc[:7].reset_index(drop=True),old5.reset_index(drop=True),check_exact=True)
P['shared_mask_mlp']={'method':'shared_mask_mlp','label':'Shared masked MLP','colour':'#444444','marker':'h'}
fig=plt.figure(figsize=(5.76,4))
txt(fig,46,3,'Six incomplete input combinations',fontsize=10,weight='bold')
txt(fig,46,17,'Five-seed means; key comparators shown with 95% CIs',fontsize=7.6,color='#73818D')
ax=axrect(fig,46,36,358,160)
ax.set(xlim=(.031,.177),ylim=(.242,.381),xticks=[.04,.08,.12,.16],yticks=[.25,.28,.31,.34,.37])
ax.set_xlabel('Brier score (lower is better)',fontsize=8.8,labelpad=4)
ax.set_ylabel('AUPRC (higher is better)',fontsize=8.8,labelpad=5)
ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',color='#E9EDF0',lw=.45)
records=[]
for _,r in D5.iterrows():
 p=P[r.method];x=float(r.Brier);y=float(r.AUPRC)
 if r.intervals_shown:
  eb=ax.errorbar(x,y,xerr=[[x-r.Brier_ci_low],[r.Brier_ci_high-x]],yerr=[[y-r.AUPRC_ci_low],[r.AUPRC_ci_high-y]],fmt='none',ecolor=p['colour'],elinewidth=.75,capsize=2.5,alpha=.72,zorder=2)
  assert np.allclose(eb[2][0].get_segments()[0],[[r.Brier_ci_low,y],[r.Brier_ci_high,y]],rtol=0,atol=1e-15)
  assert np.allclose(eb[2][1].get_segments()[0],[[x,r.AUPRC_ci_low],[x,r.AUPRC_ci_high]],rtol=0,atol=1e-15)
 l,=ax.plot(x,y,marker=p['marker'],ms=5.2 if r.method=='proposed' else 4.7,mfc=p['colour'] if r.method=='proposed' else 'white',mec=p['colour'],mew=.95,ls='none',zorder=7 if r.method=='proposed' else 6 if r.method=='shared_mask_mlp' else 5)
 assert l.get_xdata()[0]==x and l.get_ydata()[0]==y
 records.append({'method':r.method,'point':[x,y],'confidence_intervals_shown':bool(r.intervals_shown),'coordinates_exact':True})
legend=[('proposed',46,235,'Our model (1 fusion model/seed)'),('combination_specific',238,235,'Separate models (7 fusion models/seed)'),('drfuse_style',46,248,'DrFuse (adapted)'),('zerofill_concat',238,248,'Zero-filled concatenation'),('medfuse_style',46,261,'MedFuse (adapted)'),('zerofill_transformer',238,261,'Zero-filled Transformer'),('zerofill_weighted',46,274,'Zero-filled weighted fusion'),('shared_mask_mlp',238,274,'Shared masked MLP')]
for method,x,y,label in legend:
 p=P[method];drawmark(fig,x,y,p['marker'],p['colour'],method=='proposed',5 if method=='proposed' else 4.6)
 txt(fig,x+10,y-4.1,label,fontsize=7.8,weight='bold' if method=='proposed' else 'normal')
checks['fig5_tradeoff']={'methods':records,'all_original_seven_rows_unchanged':True,'original_axes_limits_and_canvas_retained':True,'original_colors_and_markers_retained':True,'additional_method':'Shared masked MLP','model_seeds':5,'ci':'95% patient-cluster bootstrap, 2000 replicates; per-combination score then macro6 then mean5','displacement':False}
D5.to_csv(O/'fig5_source_data.csv',index=False,float_format='%.17g')
(O/'palette.json').write_text(json.dumps({'methods':list(P.values())},ensure_ascii=False,indent=2),encoding='utf-8')
export(fig,'fig5_tradeoff')

# Supplementary probability distributions: one separate ECDF per model seed.
pred=source(S/'p106_weighted/results/weighted_diagnostic_predictions.parquet')
d=pd.read_parquet(pred);assert d.shape[0]==3503*5*7
codes=['001','010','100','011','101','110','111']
labels=['Labs only','ECG only','CXR only','ECG + Labs','CXR + Labs','CXR + ECG','Complete']
seeds=sorted(d.seed.unique());assert seeds==list(range(20260904,20260909))
styles=[('#24587B','-'),('#A4584A',(0,(4,1.5))),('#527969',(0,(1,1.1))),('#6F64A0',(0,(4,1.2,1,1.2))),('#887344',(0,(6,1.4,1,1.4,1,1.4)))]
fig=plt.figure(figsize=(5.76,3.85))
txt(fig,38,3,'Zero-filled weighted fusion: probability distributions',fontsize=9.7,weight='bold')
txt(fig,38,18,'Five model seeds; 3,503 admissions / 3,295 patients; 207 deaths',fontsize=7.7,color='#73818D')
metrics=[];ecdf=[]
for ci,(code,label) in enumerate(zip(codes,labels)):
 row,col=divmod(ci,4);left=38+col*94.0;top=49+row*108
 ax=axrect(fig,left,top,81,82)
 ax.set_title(label,fontsize=8.2,loc='left',pad=6,weight='bold')
 for si,(seed,(colour,ls)) in enumerate(zip(seeds,styles)):
  g=d[(d.combination==code)&(d.seed==seed)]
  assert len(g)==3503 and g.hadm_id.nunique()==3503 and g.subject_id.nunique()==3295 and int(g.label.sum())==207
  p=g.probability_original.to_numpy();assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
  x,count=np.unique(p,return_counts=True);f=np.cumsum(count)/len(p)
  xp=np.r_[0.,x,1.];yp=np.r_[0.,f,1.]
  line,=ax.step(xp,yp,where='post',color=colour,lw=.8,ls=ls,alpha=.96,zorder=3+si*.1)
  assert np.array_equal(line.get_xdata(),xp) and np.array_equal(line.get_ydata(),yp)
  ecdf.extend({'combination':code,'input_label':label,'seed':int(seed),'probability':float(a),'cumulative_admission_fraction':float(b)} for a,b in zip(xp,yp))
  metrics.append({'combination':code,'input_label':label,'seed':int(seed),'admissions':len(g),'patients':g.subject_id.nunique(),'deaths':int(g.label.sum()),'mean_probability':p.mean(),'AUPRC':average_precision_score(g.label,p),'Brier':brier_score_loss(g.label,p)})
 ax.set(xlim=(0,1),ylim=(0,1.015),xticks=[0,.5,1],yticks=[0,.5,1])
 ax.set_xticklabels(['0','0.5','1']);ax.set_yticklabels(['0','0.5','1'])
 ax.tick_params(labelsize=7,pad=2,length=2,width=.45)
 if col:ax.tick_params(labelleft=False)
 ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(color='#E9EDF0',lw=.4)
# Common labels and a dedicated legend occupying the eighth panel.
fig.text(12/414.72,1-145/(3.85*72),'Cumulative fraction of admissions',rotation=90,ha='center',va='center',fontsize=8.5)
txt(fig,134,261,'Predicted mortality probability',fontsize=8.5)
legax=axrect(fig,320,157,81,82);legax.axis('off')
handles=[Line2D([],[],color=c,ls=ls,lw=1.05) for c,ls in styles]
legax.legend(handles,[f'S{i+1}' for i in range(5)],loc='upper left',bbox_to_anchor=(0,1.04),frameon=False,fontsize=7.7,title='Model seed',title_fontsize=8.2,handlelength=2.7,borderaxespad=0,labelspacing=.6,handletextpad=.7)
pd.DataFrame(ecdf).to_csv(O/'figS2_ecdf_source.csv',index=False,float_format='%.17g')
pd.DataFrame(metrics).to_csv(O/'figS2_metrics_each_seed.csv',index=False,float_format='%.17g')
checks['figS2_weighted_probabilities']={'source_probability_column':'probability_original','panels':7,'curves':35,'admissions_per_curve':3503,'patients_per_curve':3295,'deaths_per_curve':207,'seed_mapping':{f'S{i+1}':int(s) for i,s in enumerate(seeds)},'all_probability_axis_limits':[0,1],'ecdf':'Exact step ECDF per seed; ties collapsed using counts. Boundaries (0,0) and (1,1) included.','pooled_across_seeds':False,'displacement':False,'smoothing':False,'all_combinations_retained':True,'metrics_recomputed_from_original_probabilities':metrics}
refmetrics=pd.read_csv(source(S/'p106_weighted/results/probability_metrics_each_seed.csv'),dtype={'combination':str},float_precision='round_trip')
checkmetrics=pd.DataFrame(metrics).merge(refmetrics,on=['seed','combination'],suffixes=('_regenerated','_source'),validate='one_to_one')
maxdiff={k:float(np.max(np.abs(checkmetrics[k+'_regenerated']-checkmetrics[k+'_source']))) for k in ['mean_probability','AUPRC','Brier']}
assert all(v<1e-14 for v in maxdiff.values()),maxdiff
checks['figS2_weighted_probabilities']['metric_max_absolute_difference_from_existing_results']=maxdiff
export(fig,'figS2_weighted_probabilities')
(O/'figure_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
outputs=[{'file':str(p.relative_to(O)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in O.rglob('*') if p.is_file() and 'mplconfig' not in str(p) and p.name!='figure_manifest.json']
(O/'figure_manifest.json').write_text(json.dumps({'sources':source_manifest,'outputs':outputs},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:{x:y for x,y in v.items() if x not in ['methods','metrics_recomputed_from_original_probabilities']} for k,v in checks.items()},ensure_ascii=False,indent=2))


