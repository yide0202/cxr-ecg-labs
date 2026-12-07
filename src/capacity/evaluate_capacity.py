from pathlib import Path
import sys,os,json,hashlib
C=Path(__file__).resolve().parent;S=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/supplementary_validation_cxr_early_v1');O=S.parent/'mainline_retrain_v2'
sys.dont_write_bytecode=True;sys.path.insert(0,str(C/'src'));os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,pandas as pd,torch
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score,log_loss
from masked_transformer import CompleteModel
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((C/'TRAINING_COMPLETE.json').read_text());assert lock['status']=='COMPLETE';assert len(lock['runs'])==5
# Commit all five selected checkpoint hashes before reading supplementary features.
(C/'EVALUATION_LOCK.json').write_text(json.dumps({'training_lock_sha256':sha(C/'TRAINING_COMPLETE.json'),'checkpoints':{str(r['seed']):r['checkpoint_sha256'] for r in lock['runs']},'retuning':False,'threshold':.5,'conditions':['001','010','100','011','101','110','111']},indent=2))
y=pd.read_parquet(S/'data/cohort.parquet').hospital_expire_flag.to_numpy();assert len(y)==3503 and y.sum()==207
codes=('001','010','100','011','101','110','111');rows=[];training=[]
for r in lock['runs']:
 seed=r['seed'];label=f'seed{seed-20260903:02d}';run=C/label;assert sha(run/'best.ckpt')==r['checkpoint_sha256'];state=torch.load(run/'best.ckpt',map_location='cpu',weights_only=False);model=CompleteModel(state['config']).cuda().eval().requires_grad_(False);features={}
 for m in ['cxr','ecg','labs']:
  folder=S/f'features/{seed}';man=json.loads((folder/f'{m}_manifest.json').read_text());assert sha(folder/f'{m}.npy')==man['files'][f'{m}.npy'];features[m]=np.load(folder/f'{m}.npy',mmap_mode='r',allow_pickle=False)
 model.load_state_dict(state['model'],strict=True);logs={}
 with torch.no_grad():
  for code in codes:
   z=[]
   for start in range(0,len(y),16):
    b={m:torch.from_numpy(np.array(a[start:start+16],copy=True)).cuda() for m,a in features.items()};mask=torch.tensor([[v=='1' for v in code]],device='cuda').expand(len(b['cxr']),-1);z.extend(model(b,mask).cpu().numpy().tolist())
   z=np.asarray(z,np.float32);assert np.isfinite(z).all();logs[code]=z;p=expit(z.astype(np.float64));rows.append({'capacity':'lightweight','seed':seed,'condition':code,'AUPRC':average_precision_score(y,p),'AUROC':roc_auc_score(y,p),'Brier':np.mean((p-y)**2)})
 np.savez(run/'supplementary_logits.npz',**logs)
 old=json.loads((O/f'06_runs/proposed_runs/proposed_{label}/metrics.json').read_text());hist=json.loads((O/f'06_runs/proposed_runs/proposed_{label}/history.json').read_text())
 for capacity,best,final,be,fe,param in [('current',old['selection'],hist[-1]['selection'],old['best_epoch'],len(hist),hist[0]['trainable_parameters']),('lightweight',r['best'],r['final'],r['best_epoch'],r['final_epoch'],r['trainable_parameters'])]:
  training.append({'capacity':capacity,'seed':seed,'best_epoch':be,'final_epoch':fe,'best_val_AUPRC':best['AUPRC'],'final_val_AUPRC':final['AUPRC'],'delta_val_AUPRC':final['AUPRC']-best['AUPRC'],'best_val_loss':best['loss'],'final_val_loss':final['loss'],'delta_val_loss':final['loss']-best['loss'],'trainable_parameters':param})
 del model;torch.cuda.empty_cache()
metrics=pd.DataFrame(rows);old=pd.read_csv(S/'results/metrics_each_seed.csv');old=old[(old.method=='proposed')&old.condition.str.startswith('combination_')].copy();old['capacity']='current';old['condition']=old.condition.str.replace('combination_','',regex=False);metrics=pd.concat([metrics,old[['capacity','seed','condition','AUPRC','AUROC','Brier']]],ignore_index=True)
extra=[]
for (capacity,seed),g in metrics.groupby(['capacity','seed']):
 for name,part in [('macro6',g[g.condition!='111']),('macro7',g)]:extra.append({'capacity':capacity,'seed':seed,'condition':name,**{m:part[m].mean() for m in ['AUPRC','AUROC','Brier']}})
metrics=pd.concat([metrics,pd.DataFrame(extra)],ignore_index=True);metrics.to_csv(C/'supplementary_metrics.csv',index=False);tr=pd.DataFrame(training);tr.to_csv(C/'training_comparison.csv',index=False)
summary=metrics.groupby(['capacity','condition'])[['AUPRC','AUROC','Brier']].agg(['mean','std']);summary.to_csv(C/'supplementary_summary.csv')
(C/'COMPLETE.json').write_text(json.dumps({'status':'COMPLETE','five_seeds':True,'inputs_readonly':True,'evaluation_after_checkpoint_lock':True,'lightweight_new_fits':5,'reused_current_fits':5,'no_figure_changed':True},indent=2))
print(tr.groupby('capacity')[['best_epoch','best_val_AUPRC','best_val_loss','trainable_parameters']].mean().to_string());print(summary.loc[(slice(None),['111','macro6']),:].to_string())
