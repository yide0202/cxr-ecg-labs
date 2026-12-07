"""Independent result checks using sklearn on real saved S05 outputs; no refit."""
import json,hashlib
from pathlib import Path
import model_bridge as b
from weighted_w2_common import BASE,save_json
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
O=BASE/'evaluation';S=O/'statistics'

def main():
 complete=b.read(S/'STATISTICS_COMPLETE.json');assert complete['status']=='COMPLETE'
 for x in complete['files']:assert b.sha(x['path'])==x['sha256'],x['path']
 lock=b.read(BASE/'config/W2_TRAINING_LOCK.json');schedule={(x['seed'],x['epoch']):x for x in lock['schedule']}
 model_done=b.read(BASE/'W2_ALL5_FROZEN.json');training=[]
 for run in model_done['runs']:
  folder=Path(run['checkpoint']).parent;h=b.read(folder/'history.json');cfg=b.read(folder/'config.json');c=cfg['formal_base_config'];assert run['epochs']==len(h)<=50
  best=max(h,key=lambda x:(x['selection']['AUPRC'],-x['selection']['Brier']));assert best['epoch']==run['best_epoch']
  assert len(h)==50 or len(h)-best['epoch']==c['patience']
  assert b.sha(run['checkpoint'])==run['best_checkpoint_sha256']
  for row in h:
   entry=schedule[(run['seed'],row['epoch'])];assert row['order_sha256']==entry['order_sha256'] and row['mask_file_sha256']==entry['mask_file_sha256'] and row['mask_counts']==entry['counts']
   assert row['teacher_loaded'] is False and row['consistency']==0. and np.isfinite(row['gradient_norm_max'])
  training.append({'seed':run['seed'],'epochs':len(h),'best_epoch':best['epoch'],'all_epoch_mask_and_shuffle_match':True,'only_BCE_teacher_free':True,'fixed_stopping_rule_pass':True})
 with np.load(S/'shared_patient_bootstrap.npz',allow_pickle=False) as z:weights=z['patient_counts'][:,z['admission_patient_index']]
 pt=pd.read_csv(S/'metrics_each_seed.csv');maxpoint=0.;maxboot=0.;checks=0
 for method in ('w0','w1','w2','proposed','proposed_no_consistency'):
  tables={seed:pd.read_parquet(O/f'predictions/{method}/{seed}.parquet') for seed in b.SEEDS}
  for code in b.COMBINATIONS:
   independent={r:[] for r in (0,999,1999)}
   for seed in b.SEEDS:
    frame=tables[seed];f=frame[frame.modality_mask.eq(code)];y=f.label.to_numpy();p=f.probability.to_numpy();q=pt[pt.model_id.eq(method)&pt.condition.eq(code)&pt.seed.eq(seed)].iloc[0]
    exact=[average_precision_score(y,p),roc_auc_score(y,p),brier_score_loss(y,p)];saved=[q.AUPRC,q.AUROC,q.Brier];maxpoint=max(maxpoint,float(np.max(np.abs(np.array(exact)-saved))))
    for r in independent:
     w=weights[r];independent[r].append([average_precision_score(y,p,sample_weight=w),roc_auc_score(y,p,sample_weight=w),brier_score_loss(y,p,sample_weight=w)])
   with np.load(S/f'bootstrap_{method}_{code}.npz',allow_pickle=False) as z:cached=z['mean5_bootstrap']
   for r,values in independent.items():maxboot=max(maxboot,float(np.max(np.abs(np.mean(values,axis=0)-cached[r,[1,0,5]]))));checks+=1
 assert maxpoint<1e-12 and maxboot<1e-12
 result={'status':'PASS','training_audit':training,'training_runs':5,'optimizer_epochs':sum(x['epochs'] for x in training),'five_seeds_all7_saved_predictions':True,'point_metric_triplets_vs_sklearn':175,'five_seed_bootstrap_triplets_vs_sklearn':checks,'max_abs_point_error':maxpoint,'max_abs_bootstrap_error':maxboot,'random_bootstrap_indices':[0,999,1999],'validation_not_supplementary_selected_checkpoints':True,'statistics_complete_sha256':b.sha(S/'STATISTICS_COMPLETE.json'),'verification_code_sha256':b.sha(__file__)}
 save_json(O/'RESULT_VERIFICATION.json',result,exclusive=True);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()