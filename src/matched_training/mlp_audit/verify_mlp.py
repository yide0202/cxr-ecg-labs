from pathlib import Path
import json, hashlib, datetime, sys
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
S=Path(__import__('os').environ['TOPIC1_P105_P106_ROOT'])
E=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
V=S/'p105_mlp/evaluation'
O=Path(__file__).resolve().parent
assert O.is_relative_to(Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT']))
readset={}
checks=[]
def sha(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()
def record(p):
    p=Path(p)
    if str(p) not in readset: readset[str(p)]=sha(p)
    return p
def j(p): return json.loads(record(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(record(p),dtype={'condition':str,'combination':str})
def npz(p):return np.load(record(p),allow_pickle=False)
def ck(ok,msg):
    if not bool(ok): raise AssertionError(msg)
    checks.append(msg)
def save(n,d): (O/n).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
lock=j(S/'configs/P105_TRAINING_LOCK.json')
frozen=j(S/'p105_mlp/MODELS_FROZEN.json')
plan=j(V/'EVALUATION_PLAN_LOCK.json')
complete=j(V/'EVALUATION_COMPLETE.json')
print('Checking source and locked artifacts',flush=True)
for rel,h in lock['files'].items():ck(sha(record(S/rel))==h,'training lock '+rel)
for r in j(S/'configs/SOURCE_RECEIPTS.json')+j(S/'configs/SOURCE_MASK_RECEIPTS.json')+j(V/'SOURCE_COPY_RECEIPTS.json'):
    ck(sha(record(r['source']))==r['sha256'],'source receipt '+r['source'])
    if r.get('path'):ck(sha(record(S/r['path']))==r['sha256'],'copied receipt '+r['path'])
ck(sha(record(S/'configs/P105_TRAINING_LOCK.json'))==frozen['training_lock_sha256'],'training lock binding')
ck(sha(record(S/'p105_mlp/MODELS_FROZEN.json'))==plan['models_frozen_sha256'],'freeze before evaluation binding')
train=pd.read_parquet(record(S/'inputs/data/train/cohort.parquet'))
val=pd.read_parquet(record(S/'inputs/data/validation/cohort.parquet'))
ck(len(train)==5416 and train.subject_id.nunique()==4891 and train.hospital_expire_flag.sum()==514,'train cohort totals')
ck(len(val)==418 and val.subject_id.nunique()==416 and val.hospital_expire_flag.sum()==53,'validation cohort totals')
ck(set(train.subject_id).isdisjoint(val.subject_id),'train and validation patient disjoint')
common=['d','dropout','strategy','initialization','cxr','batch_size','precision','augmentation','optimizer','lr','betas','weight_decay','loss','pos_weight','max_epochs','min_epochs','patience','min_delta','gradient_clip','scheduler','scheduler_mode','scheduler_factor','scheduler_patience','sample_distribution','lambda_cons','missing_mode','selection','num_workers','seed','seed_label']
runs=[]; actualmask=commonorder=0
for i,seed in enumerate(range(20260904,20260909),1):
    run=S/f'p105_mlp/runs/shared_mask_mlp_seed{i:02}'
    ref=E/f'mainline_retrain_v2/06_runs/consistency_ablation_runs/proposed_no_consistency_seed{i:02}'
    cfg=j(run/'config.yaml'); rcfg=j(ref/'config.yaml')
    ck(all(cfg[k]==rcfg[k] for k in common),f'{seed} matched recipe')
    ck(cfg['teacher_source'] is None and cfg['lambda_cons']==0 and rcfg['lambda_cons']==0,f'{seed} no teacher objective')
    hist=j(run/'history.json');rh=j(ref/'history.json'); metrics=j(run/'metrics.json');man=j(run/'run_manifest.json');initial=j(run/'initialization.json')
    ck(man['status']=='COMPLETE' and man['teacher_used']==False,f'{seed} run complete')
    for rel,h in man['artifacts'].items():ck(sha(record(run/rel))==h,f'{seed} saved artifact {rel}')
    state=torch.load(record(run/'best.ckpt'),map_location='cpu',weights_only=True)
    last=torch.load(record(run/'last.ckpt'),map_location='cpu',weights_only=True)
    ck(state['config']==cfg and last['config']==cfg,f'{seed} checkpoint config')
    ck(sum(t.numel() for t in state['model'].values())==369665,f'{seed} checkpoint parameter count')
    ck(sum(t.numel() for k,t in state['model'].items() if 'projection' in k)==319872,f'{seed} projection parameter count')
    bestap=-np.inf;bestbr=np.inf;bestepoch=0;bad=0
    for row in hist:
        ep=row['epoch'];ms=S/f'04_masks/train/full50/seed{i:02}_epoch{ep:03}.npy';om=E/f'mainline_retrain_v2/04_masks/train/full50/seed{i:02}_epoch{ep:03}.npy'
        ck(sha(record(ms))==row['mask_file_sha256']==sha(record(om)),f'{seed} epoch {ep} original mask');actualmask+=1
        mask=np.load(ms,allow_pickle=False);ck(mask.shape==(5416,3) and np.all(mask.any(axis=1)),f'{seed} mask shape {ep}')
        g=torch.Generator().manual_seed(seed+ep*100003)
        order=list(torch.utils.data.DataLoader(list(range(5416)),batch_size=16,shuffle=True,generator=g,num_workers=0,drop_last=False))
        od=np.concatenate([x.numpy() for x in order]).astype(np.int64)
        ck(hashlib.sha256(od.tobytes()).hexdigest()==row['order_sha256'],f'{seed} epoch {ep} batch order')
        if ep<=len(rh):ck(row['order_sha256']==rh[ep-1]['order_sha256'],f'{seed} common epoch {ep} order');commonorder+=1
        ck(row['consistency']==0 and row['train_loss']==row['train_bce'],f'{seed} BCE only epoch {ep}')
        ap=row['selection']['AUPRC'];br=row['selection']['Brier']
        ck(abs(ap-np.mean([v['AUPRC'] for v in row['validation'].values()]))<1e-14,f'{seed} macro7 selector epoch {ep}')
        if ap>bestap or (ap==bestap and br<bestbr):bestap,bestbr,bestepoch,bad=ap,br,ep,0
        else:bad+=1
        if ep<len(hist):ck(not(ep>=cfg['min_epochs'] and bad>=cfg['patience']),f'{seed} no earlier stopping {ep}')
    ck(bestepoch==state['epoch']==metrics['best_epoch']==man['best_epoch'],f'{seed} selected checkpoint')
    ck(len(hist)==last['epoch']==metrics['epochs'] and bad==15,f'{seed} final epoch and patience')
    ck(sha(run/'best.ckpt')==frozen['runs'][i-1]['checkpoint_sha256'],f'{seed} frozen checkpoint hash')
    runs.append(dict(seed=seed,epochs=len(hist),best_epoch=bestepoch,parameters=369665,checkpoint_sha256=sha(run/'best.ckpt'),reference_epochs=len(rh),teacher_cache_in_reference_config=rcfg['teacher_source'],teacher_loss_used=False,training_started=man['started'],training_completed=man['completed']))
print('Training audit passed; recomputing frozen outputs and 2000 paired draws',flush=True)
cohort=pd.read_parquet(record(V/'inputs/cohort.parquet')); y=cohort.hospital_expire_flag.to_numpy(dtype=np.float64)
b=npz(V/'statistics/paired_patient_bootstrap.npz');orig=npz(V/'inputs/original_patient_bootstrap.npz')
for key in ['patient_ids','admission_patient_index','patient_counts']:ck(np.array_equal(b[key],orig[key]),'same original bootstrap '+key)
ck(np.array_equal(b['patient_ids'][b['admission_patient_index']],cohort.subject_id.to_numpy()),'cluster row alignment')
ck(len(y)==3503 and y.sum()==207 and len(b['patient_ids'])==3295,'supplementary denominator')
counts=b['patient_counts'];inv=b['admission_patient_index'];w=counts[:,inv].astype(np.float64)
ck(np.all(counts.sum(axis=1)==3295),'3295 patients sampled per bootstrap')
methods=b['methods'].tolist();seeds=b['seeds'].tolist();conds=b['conditions'].tolist();metricsnames=b['metrics'].tolist()
point=np.zeros((3,5,9,2));draw=np.zeros((3,5,9,2000,2))
long=pd.read_parquet(record(V/'results/all_predictions.parquet'))
ck(len(long)==245210,'all 245210 saved predictions present')
allman=[]
def metrics_for(p, weights):
    order=np.argsort(-p,kind='stable');ends=np.r_[np.flatnonzero(np.diff(p[order])),len(p)-1]
    sw=weights[:,order];ys=y[order]
    tp=np.cumsum(sw*ys,axis=1)[:,ends];total=np.cumsum(sw,axis=1)[:,ends]
    precision=np.divide(tp,total,out=np.zeros_like(tp),where=total!=0)
    ap=(precision*np.diff(tp,axis=1,prepend=0.)).sum(axis=1)/(weights@y)
    br=(weights@((p-y)**2))/weights.sum(axis=1)
    return np.column_stack((ap,br))
for mi,method in enumerate(methods+['proposed']):
    for si,seed in enumerate(seeds):
        if method=='proposed':
            src=E/f'supplementary_validation_cxr_early_v1/predictions/{seed}/proposed'
            logs=npz(src/'logits.npz');man=j(src/'manifest.json')
            ck(sha(src/'logits.npz')==man['file_sha256'],f'{seed} original main prediction hash')
            allman.append(dict(seed=seed,checkpoint_bindings=man['bindings'],predictions_sha256=man['file_sha256']))
        else:logs=npz(V/f'results/{method}_{seed}_logits.npz')
        if method=='proposed_no_consistency':
            saved=npz(V/f'inputs/predictions/{seed}/logits.npz')
            for code in conds[:7]:ck(np.array_equal(saved['combination_'+code],logs['combination_'+code]),f'{seed} lambda0 original logits '+code)
        for ci,code in enumerate(conds[:7]):
            z=np.asarray(logs['combination_'+code],dtype=np.float64);p=expit(z)
            if method!='proposed':
                rows=long[(long.method==method)&(long.model_seed==seed)&(long.combination==code)]
                ck(len(rows)==3503 and np.array_equal(rows.sample_id_hash.to_numpy(),cohort.sample_id_hash.to_numpy()),f'{method} {seed} {code} row IDs')
                ck(np.array_equal(rows.label.to_numpy(),y) and np.array_equal(rows.subject_id.to_numpy(),cohort.subject_id.to_numpy()),f'{method} {seed} {code} label patient alignment')
                ck(np.max(np.abs(rows.probability.to_numpy()-p))<1e-14 and np.array_equal(rows.logit.to_numpy(),z),f'{method} {seed} {code} saved probability')
            point[mi,si,ci]=metrics_for(p,np.ones((1,len(y))))[0]
            for start in range(0,2000,100):draw[mi,si,ci,start:start+100]=metrics_for(p,w[start:start+100])
        point[mi,si,7]=point[mi,si,:6].mean(0);point[mi,si,8]=point[mi,si,:7].mean(0)
        draw[mi,si,7]=draw[mi,si,:6].mean(0);draw[mi,si,8]=draw[mi,si,:7].mean(0)
        print('Recomputed',method,seed,flush=True)
pt_error=float(np.max(np.abs(point[:2]-b['points'])));draw_error=float(np.max(np.abs(draw[:2]-b['draws'])))
ck(pt_error<2e-14 and draw_error<2e-14,'all absolute point and bootstrap metrics reproduced')
summary=csv(V/'statistics/metrics_mean_sd_patient_ci.csv');pairs=csv(V/'statistics/paired_differences.csv')
summary_records=[];pair_records=[]
for mi,method in enumerate(methods):
 for ci,condition in enumerate(conds):
  for ki,metric in enumerate(metricsnames):
   mean=float(point[mi,:,ci,ki].mean());sd=float(point[mi,:,ci,ki].std(ddof=1));low,high=np.quantile(draw[mi,:,ci,:,ki].mean(0),[.025,.975])
   old=summary[(summary.method==method)&(summary.condition==condition)&(summary.metric==metric)].iloc[0]
   ck(max(abs(mean-old['mean']),abs(sd-old.sample_sd),abs(low-old.ci_low),abs(high-old.ci_high))<2e-14,f'summary {method} {condition} {metric}')
   summary_records.append(dict(method=method,condition=condition,metric=metric,mean=mean,seed_sd=sd,ci_low=float(low),ci_high=float(high)))
for ci,condition in enumerate(conds):
 for ki,metric in enumerate(metricsnames):
  delta=point[0,:,ci,ki]-point[1,:,ci,ki];boots=(draw[0,:,ci,:,ki]-draw[1,:,ci,:,ki]).mean(0);low,high=np.quantile(boots,[.025,.975])
  old=pairs[(pairs.condition==condition)&(pairs.metric==metric)].iloc[0]
  ck(max(abs(delta.mean()-old.delta_mlp_minus_u12_zero),abs(low-old.ci_low),abs(high-old.ci_high))<2e-14,f'paired summary {condition} {metric}')
  pair_records.append(dict(condition=condition,metric=metric,delta_mlp_minus_lambda0=float(delta.mean()),seed_sd=float(delta.std(ddof=1)),ci_low=float(low),ci_high=float(high)))
added=[]
for ki,metric in enumerate(metricsnames):
 ci=7;d=point[0,:,ci,ki]-point[2,:,ci,ki];low,high=np.quantile((draw[0,:,ci,:,ki]-draw[2,:,ci,:,ki]).mean(0),[.025,.975]);al,ah=np.quantile(draw[0,:,ci,:,ki].mean(0),[.025,.975])
 added.append(dict(condition='macro6_incomplete',metric=metric,mlp_mean=float(point[0,:,ci,ki].mean()),mlp_ci_low=float(al),mlp_ci_high=float(ah),our_model_mean=float(point[2,:,ci,ki].mean()),delta_mlp_minus_our_model=float(d.mean()),delta_ci_low=float(low),delta_ci_high=float(high)))
save('table5_added_contrast.json',dict(status='PASS',purpose='New descriptive derivation to preserve Table 5 MLP-minus-Our-model column definition; not the prelocked teacher-free comparison.',seeds=seeds,cohort=dict(admissions=3503,patients=3295,deaths=207),replicates=2000,original_bootstrap_seed=20260908,original_counts_equal=True,main_model_manifests=allman,results=added))
save('results_verified.json',dict(absolute=summary_records,paired_mlp_minus_lambda0=pair_records))
save('source_hashes_before.json',readset)
after={p:sha(p) for p in readset};ck(after==readset,'all sources unchanged during audit');save('source_hashes_after.json',after)
save('audit_p105.json',dict(status='PASS',created=datetime.datetime.now().astimezone().isoformat(),scope='Independent read-only artifact/config/history/output/statistical verification; no training and no network inference.',checks_passed=len(checks),source_files_verified=len(readset),source_hashes_unchanged=True,locked_files=len(lock['files']),runs=runs,new_training_runs=5,actual_total_epochs=sum(r['epochs'] for r in runs),actual_original_masks_matched=actualmask,common_reference_batch_orders_matched=commonorder,checkpoint_parameters=369665,projection_parameters=319872,head_parameters=49793,paired_draw_max_abs_error=draw_error,point_max_abs_error=pt_error,chronology=dict(config_locked=lock['created'],models_frozen=frozen['created'],evaluation_locked=plan['created'],evaluation_completed=complete['completed']),new_analysis=dict(training=0,new_bootstrap_draws=0,new_inference=0),limitations=['Matched seed/mask/order/optimizer and stopping rules do not imply identical architecture-specific random/dropout trajectories, final stopping epochs or scheduler learning-rate trajectories.','Historical lambda-zero configuration bound a teacher cache, but lambda-zero skipped its loss/gradient; the new MLP does not load a teacher.','This comparison changes the full fusion architecture and parameter count; it does not isolate attention or the attention mask alone.','Chronology is supported by retained locks/manifests and hashes, not an independently timestamped registry.','Patient-cluster intervals condition on these five fits and do not include seed-resampling uncertainty; exploratory comparisons, not equivalence tests.']))
print(json.dumps(dict(status='PASS',checks=len(checks),sources=len(readset),point_error=pt_error,bootstrap_error=draw_error,table5_added=added),ensure_ascii=False),flush=True)
