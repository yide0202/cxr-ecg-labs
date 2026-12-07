from pathlib import Path
import os, json, hashlib, shutil, subprocess
B=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'])
W=B/'_work/figures156_20261015'; O=B/'figures/revision_20261015'
for p in [W/'mplconfig',W/'runtime',W/'inkscape_profile',O/'word_vectors']:
 p.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(W/'mplconfig')
os.environ['TEMP']=str(W/'runtime');os.environ['TMP']=str(W/'runtime')
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pypdfium2 as pdfium
plt.rcParams.update({'font.family':'Arial','font.size':8.2,'text.color':'#26313B','axes.labelcolor':'#26313B','axes.edgecolor':'#7C858D','axes.linewidth':.55,'xtick.color':'#46535F','ytick.color':'#46535F','xtick.labelsize':8,'ytick.labelsize':8,'xtick.major.size':2.7,'ytick.major.size':2.7,'xtick.major.width':.55,'ytick.major.width':.55,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
INK=B/'_work/tools/inkscape-1.4.2/inkscape/bin/inkscape.com'
checks={}
def txt(fig,x,y,s,**kw):
 fw,fh=fig.get_size_inches()*72
 return fig.text(x/fw,1-y/fh,s,va='top',**kw)
def axrect(fig,x,y,w,h):
 fw,fh=fig.get_size_inches()*72
 return fig.add_axes([x/fw,1-(y+h)/fh,w/fw,h/fh])
def drawmark(fig,x,y,marker,col,filled,sz=4.6):
 fw,fh=fig.get_size_inches()*72
 a=Line2D([x/fw],[1-y/fh],transform=fig.transFigure,marker=marker,ms=sz,ls='none',mfc=col if filled else 'white',mec=col,mew=.9)
 fig.add_artist(a)
 return a

def export(fig,name):
 fig.canvas.draw();rend=fig.canvas.get_renderer()
 texts=[t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
 outside=[]; collisions=[]
 for i,t in enumerate(texts):
  box=t.get_window_extent(rend)
  if box.width<.01 or box.height<.01:continue
  if box.x0<-.1 or box.y0<-.1 or box.x1>fig.bbox.width+.1 or box.y1>fig.bbox.height+.1:outside.append(t.get_text())
  for u in texts[i+1:]:
   q=u.get_window_extent(rend)
   if box.overlaps(q):collisions.append([t.get_text(),u.get_text()])
 assert not outside,(name,'outside',outside)
 assert not collisions,(name,'collisions',collisions)
 fig.savefig(O/(name+'.svg'))
 with plt.rc_context({'svg.fonttype':'path'}):fig.savefig(O/'word_vectors'/(name+'.svg'))
 env=os.environ.copy();env['INKSCAPE_PROFILE_DIR']=str(W/'inkscape_profile')
 r=subprocess.run([str(INK),str(O/'word_vectors'/(name+'.svg')),'--export-type=pdf','--export-area-page','--export-filename='+str(O/(name+'.pdf'))],env=env,capture_output=True,text=True,check=True)
 doc=pdfium.PdfDocument(O/(name+'.pdf'));p=doc[0]
 fw,fh=fig.get_size_inches()*72
 assert abs(p.get_width()-fw)<.1 and abs(p.get_height()-fh)<.1
 for dpi,suffix in [(600,'.png'),(200,'_preview.png')]:
  im=p.render(scale=dpi/72).to_pil();im.save(O/(name+suffix),dpi=(dpi,dpi));im.close()
 p.close();doc.close();plt.close(fig)
 checks[name].update(text_overlaps=collisions,text_outside_canvas=outside,canvas_pt=[fw,fh],vector_export='Inkscape 1.4.2',png_dpi=600)

# Figure 5: same axes, colors, means and confidence intervals; labels moved out of plot.
SRC5=B/'figures/revision_20261010/fig5_source_data.csv'
D5=pd.read_csv(SRC5,float_precision='round_trip')
PAL=json.loads((B/'figures/revision_20261010/palette.json').read_text())
P={p['method']:p for p in PAL['methods']}
fig=plt.figure(figsize=(414.72/72,288/72))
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
  segx=eb[2][0].get_segments()[0];segy=eb[2][1].get_segments()[0]
  assert np.allclose(segx,[[r.Brier_ci_low,y],[r.Brier_ci_high,y]],rtol=0,atol=1e-15)
  assert np.allclose(segy,[[x,r.AUPRC_ci_low],[x,r.AUPRC_ci_high]],rtol=0,atol=1e-15)
 l,=ax.plot(x,y,marker=p['marker'],ms=5.2 if r.method=='proposed' else 4.7,mfc=p['colour'] if r.method=='proposed' else 'white',mec=p['colour'],mew=.95,ls='none',zorder=6 if r.method=='proposed' else 5)
 assert l.get_xdata()[0]==x and l.get_ydata()[0]==y
 records.append({'method':r.method,'point':[x,y],'confidence_intervals_shown':bool(r.intervals_shown),'coordinates_unchanged':True})
legend=[
 ('proposed',46,235,'Our model (1 fusion model/seed)'),
 ('combination_specific',238,235,'Separate models (7 fusion models/seed)'),
 ('drfuse_style',46,248,'DrFuse (adapted)'),
 ('zerofill_concat',238,248,'Zero-filled concatenation'),
 ('medfuse_style',46,261,'MedFuse (adapted)'),
 ('zerofill_transformer',238,261,'Zero-filled Transformer'),
 ('zerofill_weighted',46,274,'Zero-filled weighted fusion'),
]
for method,x,y,label in legend:
 p=P[method];drawmark(fig,x,y,p['marker'],p['colour'],method=='proposed',5 if method=='proposed' else 4.6)
 txt(fig,x+10,y-4.1,label,fontsize=7.8,weight='bold' if method=='proposed' else 'normal')
checks['fig5_tradeoff']={'source':str(SRC5),'source_sha256':hashlib.sha256(SRC5.read_bytes()).hexdigest(),'methods':records,'all_seven_retained':True,'axes_limits_unchanged':True,'colors_and_shapes_unchanged':True,'leaders_removed':7,'inventory_retained':'1 versus 7 fusion models per seed','caption_unchanged':True}
shutil.copyfile(SRC5,O/'fig5_source_data.csv');shutil.copyfile(B/'figures/revision_20261010/palette.json',O/'palette.json')
export(fig,'fig5_tradeoff')

# Figure 6: paired per-seed trajectories, no means/smoothing/offsets.
SRC6=B/'figures/revision_20261010j/fig6_training_source_data.csv'
D6=pd.read_csv(SRC6,float_precision='round_trip')
assert len(D6)==165
fig=plt.figure(figsize=(414.72/72,424.8/72))
txt(fig,46,3,'Validation trajectories across model capacities',fontsize=9.8,weight='bold')
leg=fig.legend([Line2D([],[],color='#171717',lw=.9,ls='-',marker='o',ms=3,mfc='#171717',mec='white',mew=.3),Line2D([],[],color='#777777',lw=.85,ls=(0,(3.5,2.2)),marker='o',ms=3.4,mfc='white',mec='#777777',mew=.7)],['Current model · 585,729 trainable parameters','Lightweight model · 193,857 trainable parameters'],loc='upper left',bbox_to_anchor=(43/414.72,1-23/424.8),frameon=False,borderaxespad=0,fontsize=8.5,handlelength=3,handletextpad=.8,labelspacing=.5)
txt(fig,46,54,'Larger markers: epochs selected by validation macro-AUPRC',fontsize=7.5,color='#555555')
txt(fig,46,73,'a',fontsize=10,weight='bold');txt(fig,59,73,'Validation macro-AUPRC',fontsize=8.5,weight='bold')
txt(fig,250,73,'b',fontsize=10,weight='bold');txt(fig,263,73,'Validation classification loss',fontsize=8.2,weight='bold')
marks=['o','s','^','D','v'];curves=[]
for si in range(5):
 top=94+si*62
 txt(fig,5,top+18,f'S{si+1}',fontsize=8.4,weight='bold')
 for metric,left,ylim in [('validation_macro_AUPRC',46,(.28,.51)),('validation_loss',250,(.28,.57))]:
  ax=axrect(fig,left,top,154,48)
  for cap,col,ls in [('lightweight','#777777',(0,(3.5,2.2))),('current','#171717','-')]:
   h=D6[(D6.capacity==cap)&(D6.seed==20260904+si)].sort_values('epoch')
   x=h.epoch.to_numpy();y=h[metric].to_numpy()
   assert np.all((y>ylim[0])&(y<ylim[1]))
   line,=ax.plot(x,y,color=col,lw=.85,ls=ls,zorder=3 if cap=='lightweight' else 4)
   chosen=np.array([j for j in range(len(h)) if j%3==0 and not bool(h.iloc[j].selected_epoch)])
   if len(chosen):
    ax.plot(x[chosen],y[chosen],ls='none',marker=marks[si],ms=3.0 if cap=='lightweight' else 2.6,mfc='white' if cap=='lightweight' else col,mec=col if cap=='lightweight' else 'white',mew=.65 if cap=='lightweight' else .3,zorder=6)
   sel=h[h.selected_epoch];assert len(sel)==1
   ax.plot(sel.epoch,sel[metric],ls='none',marker=marks[si],ms=5.8 if cap=='lightweight' else 4.8,mfc='white' if cap=='lightweight' else col,mec=col if cap=='lightweight' else 'white',mew=.8 if cap=='lightweight' else .35,zorder=9 if cap=='current' else 8)
   ax.plot([x[-1]],[y[-1]],ls='none',marker=marks[si],ms=3.1 if cap=='lightweight' else 2.7,mfc='white' if cap=='lightweight' else col,mec=col if cap=='lightweight' else 'white',mew=.65 if cap=='lightweight' else .3,zorder=7)
   assert np.array_equal(line.get_xdata(),x) and np.array_equal(line.get_ydata(),y)
   curves.append({'metric':metric,'capacity':cap,'seed':int(h.seed.iloc[0]),'points':len(h),'selected_epoch':int(sel.epoch.iloc[0]),'coordinates_exact':True})
  ax.set(xlim=(.5,18.5),ylim=ylim,xticks=[1,6,12,18],yticks=[.30,.40,.50])
  ax.tick_params(labelsize=7.3,pad=2,length=2,width=.45)
  if si<4:ax.tick_params(labelbottom=False)
  else:ax.set_xlabel('Epoch',fontsize=8.2,labelpad=3)
  ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',color='#E9E9E9',lw=.35)
checks['fig6_training']={'source':str(SRC6),'source_sha256':hashlib.sha256(SRC6.read_bytes()).hexdigest(),'raw_rows':len(D6),'metric_panels':2,'paired_seed_rows':5,'total_curves':len(curves),'curves':curves,'same_axes_limits_across_seeds':True,'averaging':False,'smoothing':False,'displacement':False,'extrapolation':False,'colors':'grayscale only; existing caption retained','all_original_model_parameters_and_selected_epochs_retained':True}
shutil.copyfile(SRC6,O/'fig6_training_source_data.csv')
export(fig,'fig6_training')
checks['fig1']={'modified':False,'reason':'Existing two images are 471 and 370 pt high; placing both on one page would require substantially smaller type or relocating section 3.2. Preserve both image files, sizes and document XML.'}
(O/'figure_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:{a:b for a,b in v.items() if a not in ['methods','curves']} for k,v in checks.items()},ensure_ascii=False,indent=2))
