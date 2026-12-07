"""U12/98 only: evaluate five previously frozen checkpoints with U11 masks.

No model selection or optimization occurs here. Source inputs/masks/checkpoints
are read-only. All patient-combination rows come from the frozen NPZ, not a new
mask RNG. Cached in-memory features are per-seed official encoder outputs.
"""
import argparse,hashlib,json,sys,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.training.fusion_locked import ROOT,CFG,AUD,RUN,PLAN,require,accept,plan,read,once,rel,digest,check_hashes
from src.training.train_proposed import config_for,verify_run,METRICS
from src.models.masked_transformer import ProposedModel
from src.models.projection_heads import MODALITIES
from src.data.mask_generator import load_frozen_masks,mask_digest,COMBINATIONS
from src.data.dataloader_factory_temporal import make_dataloader
from src.data.tri_modal_dataset import sample_hash
from src.evaluation.evaluator import binary_metrics
from src.training.trainer import move_batch,write_json
from src.utils.seed import seed_everything

EVAL=RUN/'evaluation'

def state_digest(module):
    h=hashlib.sha256()
    for name,tensor in sorted(module.state_dict().items()):
        x=tensor.detach().cpu().contiguous();h.update(name.encode());h.update(str(x.dtype).encode())
        h.update(str(tuple(x.shape)).encode());h.update(x.numpy().tobytes())
    return h.hexdigest()

def locked_inputs():
    require(97);check_hashes(read(CFG/'step97_code_lock.json')['sources'])
    p=plan();lock=read(CFG/'proposed_test_evaluation_lock.json')
    if lock['status']!='LOCKED_BEFORE_TEST' or lock['plan_sha256']!=digest(PLAN):raise ValueError('Test evaluation not released')
    if lock['selection_lock_sha256']!=digest(CFG/'proposed_selection_lock.json'):raise ValueError('Selection changed')
    if [x['seed_number'] for x in lock['entries']]!=[1,2,3,4,5]:raise ValueError('Not five seeds')
    for e in lock['entries']:
        c=e['config'];verify_run(c)
        if digest(ROOT/e['run']/'best.ckpt')!=e['checkpoint_sha256']:raise ValueError('Locked checkpoint changed')
        if digest(ROOT/e['run']/'run_manifest.json')!=e['run_manifest_sha256']:raise ValueError('Training manifest changed')
    return p,lock

@torch.inference_mode()
def raw_vs_feature_witness(model,config):
    loader=make_dataloader('validation',batch_size=16,num_workers=0,modalities=list(MODALITIES),seed=config['seed'],augment=False,drop_last=False)
    raw=move_batch(next(iter(loader)),'cuda');features=model.raw_features(raw)
    maximum=0.
    # Reuse pre-existing U11 combination definitions, only on validation samples.
    from src.data.mask_generator import combination_masks
    for c in COMBINATIONS:
        mask=torch.tensor(combination_masks(raw['sample_id_hash'],c,seed=config['seed']),device='cuda')
        direct={**raw,'availability_mask':mask}
        cached={**{k:v for k,v in raw.items() if k not in MODALITIES},**{'feature_'+m:v for m,v in features.items()},'availability_mask':mask}
        d=float((model(direct).double().sigmoid()-model(cached).double().sigmoid()).abs().max())
        maximum=max(maximum,d)
    if maximum>1e-6:raise ValueError('Raw vs feature inference mismatch')
    return maximum

@torch.inference_mode()
def evaluate_entry(entry,p,lock,keys,masks,combinations):
    number=entry['seed_number'];config=entry['config'];output=EVAL/f'proposed_seed{number:02d}'
    if output.exists():
        old=read(output/'run_manifest.json')
        if old['status']!='COMPLETE' or old['evaluation_lock_sha256']!=digest(CFG/'proposed_test_evaluation_lock.json'):
            raise ValueError('Incomplete/changed evaluation; never overwrite')
        check_hashes({rel(output/n):sha for n,sha in old['artifacts'].items()});return old
    output.mkdir(parents=True)
    manifest={'status':'RUNNING','seed':config['seed'],'seed_number':number,'model_id':config['run_id'],
        'checkpoint':entry['run']+'/best.ckpt','checkpoint_sha256':entry['checkpoint_sha256'],
        'evaluation_lock_sha256':digest(CFG/'proposed_test_evaluation_lock.json'),
        'mask_manifest_sha256':p['test_mask_manifest_sha256'],'mask_file':p['test_mask_path'],
        'mask_file_sha256':digest(ROOT/p['test_mask_path']),'mask_content_sha256':mask_digest(keys,masks),
        'selection_or_optimization':False,'evaluation_reference':'real_gt','command':[sys.executable,*sys.argv]}
    write_json(output/'run_manifest.json',manifest)
    try:
        seed_everything(config['seed']);torch.set_num_threads(4)
        model=ProposedModel(config,p['encoder_sources'][config['seed_label']]).cuda()
        encoder_sha=state_digest(model.encoders)
        ckpt=torch.load(ROOT/entry['run']/'best.ckpt',map_location='cpu',weights_only=False)
        if ckpt['config']!=config:raise ValueError('Checkpoint config differs from frozen config')
        model.load_state_dict(ckpt['model'],strict=True);model.eval()
        if state_digest(model.encoders)!=encoder_sha:raise ValueError('Training changed a frozen encoder')
        witness=raw_vs_feature_witness(model,config)
        # Actual held-out dataset is constructed ONLY after every training lock.
        loader=make_dataloader('test',batch_size=16,num_workers=2,modalities=list(MODALITIES),seed=config['seed'],augment=False,drop_last=False)
        cohort=loader.dataset.cohort
        expected_keys=[sample_hash(s) for s in cohort.sample_id]
        if len(cohort)!=251 or set(keys)!=set(expected_keys):raise ValueError('Frozen mask/cohort mismatch')
        mask_lookup={(key,c):row for key,c,row in zip(keys,combinations,masks)}
        predicted={};gt={key:int(y) for key,y in zip(expected_keys,cohort.hospital_expire_flag)}
        for raw in loader:
            batch=move_batch(raw,'cuda');features=model.raw_features(batch)
            # Ephemeral features only; no write to preprocessed caches.
            values={**{'feature_'+m:v for m,v in features.items()},'sample_id_hash':raw['sample_id_hash'],
                'label':batch['label'],'split':raw['split']}
            for c in COMBINATIONS:
                current={**values,'availability_mask':torch.tensor(np.stack([mask_lookup[(k,c)] for k in raw['sample_id_hash']]),device='cuda')}
                z=model(current).double().cpu()
                if not torch.isfinite(z).all():raise FloatingPointError('Nonfinite test logits')
                prob=z.sigmoid().numpy()
                for key,label,logit,value in zip(raw['sample_id_hash'],raw['label'].int().tolist(),z.tolist(),prob):
                    if key not in gt or label!=gt[key] or (key,c) in predicted:raise ValueError('Duplicate/misaligned test prediction')
                    predicted[(key,c)]={'sample_id_hash':key,'label':label,'probability':float(value),'logit':float(logit),
                        'modality_mask':c,'model_id':config['run_id'],'seed':config['seed'],'split':'test'}
        frame=pd.DataFrame([predicted[(key,c)] for key,c in zip(keys,combinations)])
        if len(frame)!=1757 or len(predicted)!=1757:raise ValueError('Not exactly seven rows per test admission')
        if frame.sample_id_hash.tolist()!=keys or frame.modality_mask.tolist()!=combinations:raise ValueError('Frozen mask order changed')
        frame.to_parquet(output/'predictions.parquet',index=False);metrics={};files=['predictions.parquet']
        for c in COMBINATIONS:
            f=frame[frame.modality_mask.eq(c)].copy();name=f'predictions_{c}.parquet';files.append(name)
            if len(f)!=251 or not f.sample_id_hash.is_unique:raise ValueError('Missing combination predictions')
            f.to_parquet(output/name,index=False)
            metrics[c]=binary_metrics(f.label.to_numpy(),f.probability.to_numpy(),logits=f.logit.to_numpy(),threshold=.5)
        write_json(output/'metrics.json',metrics);files.append('metrics.json')
        if state_digest(model.encoders)!=encoder_sha:raise ValueError('Evaluation updated frozen encoder state')
        manifest.update(status='COMPLETE',rows=1757,combinations=7,admissions=251,patients=int(cohort.subject_id.nunique()),
            labels_aligned=True,mask_order_exact=True,frozen_encoder_state_sha256=encoder_sha,
            validation_raw_vs_features_max_abs_probability_difference=witness,
            artifacts={name:digest(output/name) for name in files})
        write_json(output/'run_manifest.json',manifest)
        print(json.dumps({'event':'SEED_TEST_EVALUATED','seed':number,'rows':1757,'raw_feature_difference':witness}),flush=True)
        del model,loader,ckpt;torch.cuda.empty_cache();return manifest
    except BaseException as error:
        manifest.update(status='ERROR',error=repr(error),traceback=traceback.format_exc());write_json(output/'run_manifest.json',manifest);raise

def main():
    p,lock=locked_inputs()
    code_lock=CFG/'step98_evaluation_code_lock.json'
    if not code_lock.exists():
        once(code_lock,{'evaluation_lock_sha256':digest(CFG/'proposed_test_evaluation_lock.json'),
            'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'sources':{name:digest(ROOT/name) for name in ['src/evaluation/evaluate_proposed.py','src/evaluation/evaluator.py','src/data/mask_generator.py']}})
    check_hashes(read(code_lock)['sources'])
    keys,masks,comb=load_frozen_masks(ROOT,p['test_mask_path'],expected_manifest_sha256=p['test_mask_manifest_sha256'])
    if len(keys)!=1757 or set(comb)!=set(COMBINATIONS):raise ValueError('Frozen test matrix malformed')
    evaluation=[evaluate_entry(e,p,lock,keys,masks,comb) for e in lock['entries']]
    # Analysis reads frozen predictions; no updates, fitting, bootstrap, or calibration.
    records=[];macro_records=[];overfit=0
    for e in lock['entries']:
        v=read(ROOT/e['run']/'metrics.json');t=read(EVAL/f'proposed_seed{e["seed_number"]:02d}'/'metrics.json')
        overfit+=int(any(x['train_loss_fell_after_best'] and (x['validation_AP_fell_after_best'] or x['validation_loss_rose_after_best']) for x in v['late_overfit_by_combination'].values()))
        for split,by in [('validation',v['validation_macro7']['combinations']),('test',t)]:
            for c in COMBINATIONS:
                records.append({'seed':e['seed'],'split':split,'combination':c,**{k:by[c][k] for k in METRICS}})
            macro_records.append({'seed':e['seed'],'split':split,**{k:float(np.mean([by[c][k] for c in COMBINATIONS])) for k in METRICS}})
    stats={'status':'COMPLETE','selected_candidate':read(CFG/'proposed_selection_lock.json')['selected_candidate'],
        'cohort_sha256':p['cohort_sha256'],'summary':{},'macro7':{},'rows':records,
        'macro_seed_rows':macro_records,'late_overfit_seed_count':overfit,'sd_definition':'sample SD ddof=1 over fixed five seeds',
        'test_samples':251,'test_patients':249,'test_deaths':23,'test_prevalence':23/251,
        'limitations':['Seven-candidate seed01 selection, not exhaustive grid.','No U13 direct missing baselines evaluated yet.',
            'No U14 CI or calibration fit performed.','Controlled missingness is not an observed clinical missingness mechanism.']}
    for split in ('validation','test'):
        stats['summary'][split]={};stats['macro7'][split]={}
        for c in COMBINATIONS:
            subset=[r for r in records if r['split']==split and r['combination']==c]
            stats['summary'][split][c]={k:{'mean':float(np.mean([r[k] for r in subset])),
                'sample_sd':float(np.std([r[k] for r in subset],ddof=1))} for k in METRICS}
        subset=[r for r in macro_records if r['split']==split]
        stats['macro7'][split]={k:{'mean':float(np.mean([r[k] for r in subset])),
            'sample_sd':float(np.std([r[k] for r in subset],ddof=1))} for k in METRICS}
    # Actual immutable input verification, before step98 is accepted.
    check_hashes(p['protected_hashes']);check_hashes(read(code_lock)['sources'])
    path=ROOT/'07_analysis/u12_statistics.json';once(path,stats)
    pd.DataFrame(records).to_csv(ROOT/'07_analysis/u12_metrics_long.csv',index=False)
    files={rel(path):digest(path),rel(ROOT/'07_analysis/u12_metrics_long.csv'):digest(ROOT/'07_analysis/u12_metrics_long.csv')}
    for e in evaluation:
        f=EVAL/f'proposed_seed{e["seed_number"]:02d}'
        files[rel(f/'run_manifest.json')]=digest(f/'run_manifest.json')
        files.update({rel(f/n):h for n,h in e['artifacts'].items()})
    manifest={'status':'FROZEN','unit':'U12','G8':'PASS','steps':list(range(91,99)),
        'plan_sha256':digest(PLAN),'selection_lock_sha256':digest(CFG/'proposed_selection_lock.json'),
        'test_evaluation_lock_sha256':digest(CFG/'proposed_test_evaluation_lock.json'),
        'evaluation_code_lock_sha256':digest(code_lock),'cohort_sha256':p['cohort_sha256'],
        'mask_manifest_sha256':p['test_mask_manifest_sha256'],'training_entries':lock['entries'],
        'evaluation_entries':evaluation,'test_prediction_rows':8795,'test_combination_files':35,
        'files':files,'preexisting_protected_files_unchanged':len(p['protected_hashes']),
        'new_input_masks_generated':False,'U13_started':False,'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    once(RUN/'manifest.json',manifest)
    accept(98,[RUN/'manifest.json',path,code_lock],seeds=5,combinations=7,prediction_rows=8795,
        individual_combination_prediction_files=35,all_frozen_masks_reused=True,
        protected_files_unchanged=len(p['protected_hashes']),G8='PASS',
        validation_macro7=stats['macro7']['validation']['AUPRC'],test_macro7=stats['macro7']['test']['AUPRC'],
        late_overfit_seed_count=overfit,issues=['Retain seed variability, overfit and fixed-threshold sensitivity limits.'])

if __name__=='__main__':main()
