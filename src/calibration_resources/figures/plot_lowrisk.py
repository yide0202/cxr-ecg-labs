from pathlib import Path
import csv,json,hashlib,os
W=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/_work/p103_p120_p104_20261104');os.environ['MPLCONFIGDIR']=str(W/'figures/mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader((W/'calibration/low_risk_five_subbins_complete_input.csv').open(encoding='utf-8-sig')))
plt.rcParams.update({'font.family':'Arial','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.6,'axes.edgecolor':'#87929a','text.color':'#26323b','axes.labelcolor':'#26323b','xtick.color':'#53606b','ytick.color':'#53606b'})
methods=[('proposed','Our model','#285d7f'),('combination_specific','Separate models','#aa5b49'),('zerofill_weighted','Zero-filled weighted fusion','#5b8496')]
fig=plt.figure(figsize=(5.76,7.75),facecolor='white')
fig.text(.1,.985,'Complete-input reliability in the lowest risk bin',fontsize=10.4,weight='bold',va='top')
fig.text(.1,.959,'Five fixed subdivisions of predicted risk below 6.67%',fontsize=8.1,va='top',color='#65727c')
fig.text(.012,.51,'Observed mortality (%)',rotation=90,va='center',fontsize=9)
fig.text(.53,.037,'Mean predicted mortality (%)',ha='center',fontsize=9)
fig.text(.1,.013,'n = admissions; d = deaths; dashed line = ideal calibration',fontsize=7.7,color='#65727c')
for k,(method,label,color) in enumerate(methods):fig.text(.1+k*.3+.128,.925,label,ha='center',va='bottom',fontsize=8.25,weight='bold')
registry=[]
for si in range(5):
 top=.899-si*.17
 fig.text(.061,top-.012,f'S{si+1}',ha='right',va='top',weight='bold',fontsize=9)
 for mi,(method,label,color) in enumerate(methods):
  subset=sorted([r for r in rows if r['method']==method and r['seed_label']==f'S{si+1}'],key=lambda r:int(r['sub_bin']))
  assert len(subset)==5
  ax=fig.add_axes([.1+mi*.3,top-.091,.256,.091]);ax.set_xlim(0,100/15);ax.set_ylim(0,35)
  ax.set_xticks([0,100/30,100/15],['0','3.33','6.67']);ax.set_yticks([0,15,30])
  ax.tick_params(length=2,pad=2,labelsize=7.3)
  if mi:ax.set_yticklabels([])
  ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#e7ebee',lw=.5);ax.set_axisbelow(True)
  ax.plot([0,100/15],[0,100/15],ls=(0,(3,2)),color='#9ba3aa',lw=.8)
  valid=[r for r in subset if int(r['admissions'])>0]
  ax.scatter([float(r['mean_predicted_risk'])*100 for r in valid],[float(r['observed_mortality'])*100 for r in valid],s=17,edgecolors=color,facecolors='white',linewidths=1.1,zorder=3,clip_on=False)
  tab=fig.add_axes([.1+mi*.3,top-.154,.256,.039]);tab.set_axis_off()
  for c,r in enumerate(subset):
   xx=(c+.5)/5
   tab.text(xx,.91,f'B{c+1}',ha='center',va='center',fontsize=6.9,color='#65727c')
   tab.text(xx,.49,r['admissions'],ha='center',va='center',fontsize=7.25)
   tab.text(xx,.07,r['deaths'],ha='center',va='center',fontsize=7.25)
   registry.append({'method':method,'seed':r['seed'],'bin':r['sub_bin'],'n':int(r['admissions']),'deaths':int(r['deaths'])})
  if mi==0:
   tab.text(-.075,.49,'n',ha='right',va='center',fontsize=7.3);tab.text(-.075,.07,'d',ha='right',va='center',fontsize=7.3)
fig.savefig(W/'figures/figS1_lowrisk.svg')
fig.savefig(W/'figures/figS1_lowrisk.pdf')
fig.savefig(W/'figures/figS1_lowrisk.png',dpi=450)
fig.savefig(W/'figures/figS1_lowrisk_preview.png',dpi=160)
(W/'figures/figS1_lowrisk_audit.json').write_text(json.dumps({'source':str(W/'calibration/low_risk_five_subbins_complete_input.csv'),'source_sha256':hashlib.sha256((W/'calibration/low_risk_five_subbins_complete_input.csv').read_bytes()).hexdigest(),'cells':registry,'unchanged_probabilities':True,'xlim_percent':[0,100/15],'ylim_percent':[0,35]},indent=2),encoding='utf-8')
print('Created 15-panel fixed-bin low-risk figure from 75 actual count cells.')

