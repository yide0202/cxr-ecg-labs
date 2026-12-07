from common import *
files=[];checks=[]
fig,axs=plt.subplots(2,3,figsize=(8.4,5.8));fig.subplots_adjust(left=.085,right=.98,top=.875,bottom=.20,hspace=.58,wspace=.24)
for row,(model,title) in enumerate([('w1','Weighted (available-slot, frozen)'),('w2','Weighted (missing-trained)')]):
 fig.text(.085,.965 if row==0 else .56,title,fontsize=11,fontweight='bold',va='top')
 for si,seed in enumerate(range(20260904,20260909)):
  path=ROOT/f's05/evaluation/predictions/{model}/{seed}.parquet';files.append(path)
  d=pd.read_parquet(path,columns=['modality_mask','probability','label','subject_id']);d['modality_mask']=d.modality_mask.astype(str).str.zfill(3)
  for col,(mask,label) in enumerate([('001','Labs only'),('010','ECG only'),('011','ECG + Labs')]):
   z=d[d.modality_mask==mask];p=z.probability.to_numpy();assert len(z)==3503 and z.subject_id.nunique()==3295 and int(z.label.sum())==207
   assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
   vals,counts=np.unique(p,return_counts=True);xp=np.r_[0.,vals,1.];yp=np.r_[0.,np.cumsum(counts)/len(p),1.]
   color,ls=STYLE[si];ax=axs[row,col];line,=ax.step(xp,yp,where='post',color=color,ls=ls,lw=1.1,label=f'S{si+1}')
   assert np.array_equal(line.get_xdata(),xp) and np.array_equal(line.get_ydata(),yp)
   checks.append({'method':title,'seed':seed,'input':label,'admissions':len(z),'patients':int(z.subject_id.nunique()),'deaths':int(z.label.sum()),'unique_probability_steps':len(vals),'mean_probability':float(p.mean()),'ecdf_mean_check':float(np.sum(vals*counts)/len(p)-p.mean())})
 for col,label in enumerate(['Labs only','ECG only','ECG + Labs']):
  ax=axs[row,col];ax.set_title(label,fontsize=10,fontweight='bold',loc='left',pad=6);ax.set(xlim=(0,1),ylim=(0,1.015),xticks=[0,.5,1],yticks=[0,.5,1]);ax.set_xticklabels(['0','0.5','1']);ax.set_yticklabels(['0','0.5','1']);ax.tick_params(labelsize=9,length=3,pad=3)
  ax.grid(color='#E9EDF0',lw=.5);ax.set_axisbelow(True)
  if col:ax.tick_params(labelleft=False)
fig.text(.02,.55,'Cumulative fraction of admissions',rotation=90,ha='center',va='center',fontsize=10)
fig.text(.535,.13,'Predicted mortality probability',ha='center',fontsize=10)
handles=[Line2D([],[],color=c,ls=ls,lw=1.4) for c,ls in STYLE]
fig.legend(handles,[f'S{i+1}'for i in range(5)],loc='lower center',bbox_to_anchor=(.535,.025),ncol=5,frameon=False,fontsize=9,title='Model seed',title_fontsize=9,handlelength=3)
export(fig,'Figure_A3_available_weighting');render('Figure_A3_available_weighting')
receipt('Figure_A3_available_weighting',files,{'panels':6,'curves':30,'curve_checks':checks,'existing_image19_unchanged':True,'source_probabilities_only_no_inference':True,'no_patient_identifiers_exported':True,'vector_output':True})
