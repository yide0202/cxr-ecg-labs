from common import *
orig=R/'assets/Figure_5.pdf';r=PdfReader(orig);p=r.pages[0];w=float(p.mediabox.width);oldh=float(p.mediabox.height);h=oldh+38
src=R/'results/weighted/metrics_mean_sd_patient_ci.csv';d=pd.read_csv(src);used=[]
fig=plt.figure(figsize=(w/72,h/72));fig.patch.set_alpha(0)
# Axis rectangle and limits of the supplied plot component.
ax=fig.add_axes([46/w,(h-36-160)/h,358/w,160/h]);ax.patch.set_alpha(0);ax.set(xlim=(.031,.177),ylim=(.242,.381));ax.axis('off')
for model,label,color,marker,xleg in [('w1','Weighted (available-slot, frozen)','#7E562F','s',46),('w2','Weighted (missing-trained)','#153A65','<',238)]:
 row={}
 for metric in ['AUPRC','Brier']:
  z=d[(d.model_id==model)&(d.condition=='macro6_missing')&(d.metric==metric)]
  if len(z)!=1:
   z=d[(d.model_id==model)&d.condition.str.contains('macro6')&(d.metric==metric)]
  assert len(z)==1
  z=z.iloc[0];row[metric]=float(z.mean_5_seeds);row[metric+'_low']=float(z.ci95_low);row[metric+'_high']=float(z.ci95_high)
 ax.errorbar(row['Brier'],row['AUPRC'],xerr=[[row['Brier']-row['Brier_low']],[row['Brier_high']-row['Brier']]],yerr=[[row['AUPRC']-row['AUPRC_low']],[row['AUPRC_high']-row['AUPRC']]],fmt='none',ecolor=color,elinewidth=.7,capsize=2,alpha=.60,zorder=4)
 ax.scatter([row['Brier']],[row['AUPRC']],marker=marker,s=27,color=color,edgecolors='white',linewidths=.3,zorder=8)
 # Legend for the weighted-fusion points.
 markerax=fig.add_axes([0,0,1,1],frameon=False);markerax.set(xlim=(0,w),ylim=(h,0));markerax.axis('off');markerax.scatter([xleg],[oldh+11],marker=marker,s=26,color=color,edgecolors='white',linewidths=.3)
 text='Weighted (available-slot,\nfrozen)' if model=='w1' else 'Weighted (missing-trained)'
 markerax.text(xleg+10,oldh+11,text,va='center',fontsize=7.6,linespacing=1.15)
 used.append({'method':label,**row})
overlay=F/'tradeoff_overlay.pdf';fig.savefig(overlay,transparent=True);fig.savefig(F/'tradeoff_overlay.svg',transparent=True);plt.close(fig)
wr=PdfWriter();out=wr.add_blank_page(w,h);out.merge_transformed_page(p,Transformation().translate(0,h-oldh));out.merge_page(PdfReader(overlay).pages[0]);wr.write(S/'Figure_5.pdf')
render('Figure_5');pd.DataFrame(used).to_csv(F/'tradeoff_points.csv',index=False,float_format='%.17g')
