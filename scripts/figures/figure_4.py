from common import *
a=R/'results/weighted/Table_A35_each_allocation.csv';b=R/'results/weighted/Table_A35_mask_variability.csv';c=R/'results/weighted/mask_composition_variability.csv'
s=pd.read_csv(a);v=pd.read_csv(b);counts=pd.read_csv(c,dtype={'mask':str});counts['mask']=counts['mask'].str.zfill(3)
methods=[('proposed','Our model','#20272B','o','-'),('combination_specific','Separate models','#A4584A','s','--'),('drfuse_restored','DrFuse (adapted)','#6F64A0','D','-.'),('flex_restored','Flex-MoE (adapted)','#A33879','+',(0,(4,1,1,1))),('w1','Weighted (available-slot, frozen)','#887344','v',(0,(5,1.4))),('w2','Weighted (missing-trained)','#218B83','^',(0,(1,1.1)))]
fig,axs=plt.subplots(2,3,figsize=(8.4,6.15));fig.subplots_adjust(left=.075,right=.985,top=.865,bottom=.245,hspace=.66,wspace=.30)
fig.text(.075,.962,'Original allocation: conditional patient 95% CI',fontsize=11,fontweight='bold',va='top')
fig.text(.075,.553,'Ten saved allocations: mean and observed min–max',fontsize=11,fontweight='bold',va='top')
used=[];handles=[]
for row in range(2):
 for col,metric in enumerate(['AUPRC','AUROC','Brier']):
  ax=axs[row,col]
  for mi,(key,label,color,marker,ls) in enumerate(methods):
   if row==0:
    z=s[(s.model==key)&(s.metric==metric)&(s.mask_seed==20260904)].sort_values('rate');y=z['mean'].to_numpy();lo=z.ci95_low.to_numpy();hi=z.ci95_high.to_numpy()
   else:
    z=v[(v.model==key)&(v.metric==metric)].sort_values('rate');y=z.mask_mean.to_numpy();lo=z.mask_min.to_numpy();hi=z.mask_max.to_numpy()
   assert len(z)==5 and np.isfinite(np.r_[y,lo,hi]).all() and np.all(lo<=y) and np.all(y<=hi)
   xx=z.rate.to_numpy()*100
   ax.fill_between(xx,lo,hi,color=color,alpha=.075,zorder=1)
   line,=ax.plot(xx,y,color=color,marker=marker,ms=4,lw=1.15,ls=ls,label=label,mfc='white' if key!='proposed' else color,zorder=4+int(key=='proposed'))
   if row==0 and col==0:handles.append(line)
   for rate,m,l,h in zip(xx,y,lo,hi):used.append({'row':'original' if row==0 else 'ten_allocations','method':label,'metric':metric,'affected_admission_percent':rate,'mean':m,'low':l,'high':h})
  ax.set_title(f"{'abcdef'[row*3+col]}  {metric} {'↓' if metric=='Brier' else '↑'}",loc='left',fontsize=10,fontweight='bold',pad=6)
  ax.set_xticks([10,30,50,70,90]);ax.set_xlim(7,93);ax.tick_params(labelsize=8.5,length=3,pad=3)
  ax.grid(axis='y',color='#E4E9ED',lw=.5);ax.set_axisbelow(True)
  if metric=='Brier':ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
  else:ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
fig.text(.53,.187,'Affected-admission fraction (%)',ha='center',fontsize=10)
fig.legend(handles,[m[1] for m in methods],loc='lower center',bbox_to_anchor=(.53,.065),ncol=2,frameon=False,fontsize=8.5,handlelength=2.5,columnspacing=1.7,labelspacing=.6)
affected=counts[counts['mask']!='111'].groupby('rate').admissions_original.sum().sort_index()
fig.text(.53,.018,'Affected admissions (n): '+', '.join(f'{int(x):,}' for x in affected),ha='center',fontsize=8.5,color='#61707B')
export(fig,'Figure_4');render('Figure_4')
pd.DataFrame(used).to_csv(F/'Figure_4_plotted_values.csv',index=False,float_format='%.17g')
