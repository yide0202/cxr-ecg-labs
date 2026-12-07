"""U08 acceptance runner. Execute only one prescribed step per invocation."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
SEED=20260904
MODALITIES=('cxr','ecg','labs')
FIELDS=(*MODALITIES,'label','availability_mask','sample_id_hash','split')
INV=ROOT/'01_inventory'; AUD=INV/'u08'; CFG=ROOT/'05_configs'
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def check(ok,message):
    if not ok: raise RuntimeError(message)
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');tmp.replace(path)
def verify_lineage(root=ROOT):
    from src.data.labs_revision import active_labs,revised_cohort
    root=Path(root); path=root/'02_cohort/cohort_index_v1.parquet'; h=digest(path)
    check(h==path.with_suffix('.sha256').read_text().split()[0],'Frozen cohort hash mismatch')
    c=pd.read_parquet(path)
    check(c.sample_id.is_unique and c.hadm_id.is_unique,'Cohort keys are not unique')
    labs_dir,revision=active_labs(root)
    current_hash=revision['cohort_revision_sha256'] if revision else h
    for folder,name,artifact in [('cxr','u05_manifest.json','cxr_processed_index.csv'),('ecg','u06_manifest.json','ecg_processed_index.csv'),('labs','u07_manifest.json','labs_features_v1.parquet')]:
        p=active_labs(root)[0] if folder=='labs' else root/'03_processed'/folder/'v1'; m=read(p/name)
        check(m['cohort_sha256']==(current_hash if folder=='labs' else h),f'{folder} cohort version mismatch')
        hashes=m['artifacts'] if folder=='cxr' else m['required_outputs']
        check(digest(p/artifact)==hashes[artifact],f'{folder} processed index/feature hash mismatch')
    check(read(root/'03_processed/cxr/v1/step40_acceptance.json')['status']=='PASS','U05 incomplete')
    check(read(root/'03_processed/ecg/v1/step48_acceptance.json')['status']=='PASS','U06 incomplete')
    check(read(active_labs(root)[0]/'step56_acceptance.json')['status']=='PASS','U07 incomplete')
    return revised_cohort(root,c,h),current_hash
def require_previous(step):
    if step>57:
        g=read(AUD/f'step{step-1}_acceptance.json')
        check(g['status']=='PASS','Previous step not passed')
        check(g['cohort_sha256']==digest(ROOT/'02_cohort/cohort_index_v1.parquet'),'Previous cohort changed')
        for p,h in g['outputs'].items(): check(digest(ROOT/p)==h,f'Previous output changed: {p}')
def accept(step,files,**results):
    h=digest(ROOT/'02_cohort/cohort_index_v1.parquet')
    result={'step':step,'status':'PASS','cohort_sha256':h,
        'outputs':{str(Path(p).relative_to(ROOT)):digest(p) for p in files},**results}
    save(AUD/f'step{step}_acceptance.json',result)
    save(AUD/'u08_status.json',{'unit':'U08','status':'COMPLETE' if step==64 else 'IN_PROGRESS',
        'completed_steps':list(range(57,step+1)),'next_step':None if step==64 else step+1,
        'cohort_sha256':h,'training_performed':False,'U09_started':False})
    print(json.dumps({k:v for k,v in result.items() if k!='outputs'},ensure_ascii=False),flush=True)
def step57():
    c,h=verify_lineage()
    check(len(c)==6088,'Unexpected frozen cohort size')
    v=read(CFG/'cxr_val_transform.json')
    schema={'version':'u08_v1','cohort_version':'v1_ecg_quality_r1','cohort_sha256':h,
       'field_order':list(FIELDS),'fields':{
       'cxr':{'dtype':'torch.float32','shape':[3,224,224],'meaning':'U05 CXR; online mild transform for train only; fixed processed tensor for evaluation',
              'range':'ImageNet normalized [0,1] pixels, numerical tolerance 2e-6',
              'lower_per_channel':[-a/b for a,b in zip(v['mean'],v['std'])],
              'upper_per_channel':[(1-a)/b for a,b in zip(v['mean'],v['std'])]},
       'ecg':{'dtype':'torch.float32','shape':[12,5000],'meaning':'U06 locked lead order, 500 Hz; unfiltered train-only per-lead z-score; no repeated normalization','range':'finite; no additional amplitude clipping'},
       'labs':{'dtype':'torch.float32','shape':[100],'meaning':'U07 50 standardized values followed by 50 indicators, in locked itemid order','range':'first 50 finite; last 50 binary, 0=internally missing and 1=observed'},
       'label':{'dtype':'torch.float32','shape':[],'allowed':[0,1],'meaning':'hospital_expire_flag only, never retrieval label; scalar for BCEWithLogitsLoss'},
       'availability_mask':{'dtype':'torch.bool','shape':[3],'modality_order':list(MODALITIES),'meaning':'True=modality supplied by selected combination; separate from Labs internal indicators','allowed_masks':[[bool(v) for v in mask] for mask in [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1)]]},
       'sample_id_hash':{'dtype':'str','shape':[],'meaning':'SHA256 of UTF8 topic1.sample.v1|sample_id, 64 lowercase hexadecimal characters; stable pseudonymous join key, not a guarantee of anonymization'},
       'split':{'dtype':'str','shape':[],'allowed':['train','validation','test'],'meaning':'frozen patient-disjoint split; no reassignment'}},
       'partial_modality_policy':'Always keep the same seven fields and tensor shapes; unavailable modalities are exact zeros and mask False. Never hide I/O failure as missingness; empty combinations forbidden.',
       'batch_shapes':{'cxr':['B',3,224,224],'ecg':['B',12,5000],'labs':['B',100],'label':['B'],'availability_mask':['B',3],'sample_id_hash':['B'],'split':['B']},
       'traceability':'TriModalDataset.provenance(index) returns internal cohort IDs, paths, times and processed row mappings; identifiers are not model features.',
       'randomness':'base seed 20260904; separate namespaces for sampler, workers and CXR augmentation. Per-sample augmentation depends on sample hash and epoch, not worker assignment. No random missingness masks in U08.',
       'source_lineage':{'cxr':'03_processed/cxr/v1/cxr_processed_index.csv','ecg':'03_processed/ecg/v1/ecg_processed_index.csv','labs':'03_processed/labs/v1/labs_features_v1.parquet'},
       'official_implementations':['torch.utils.data.Dataset','torch.utils.data.DataLoader','torch.utils.data.default_collate','torch.utils.data.RandomSampler','torch.utils.data.SequentialSampler','existing U05 official torchvision transforms'],
       'official_documentation':['https://docs.pytorch.org/docs/2.12/data.html','https://docs.pytorch.org/docs/2.12/notes/randomness.html']}
    path=CFG/'sample_schema.json';save(path,schema)
    check(set(schema['fields'])==set(FIELDS),'Schema missing fields')
    check(len(schema['fields']['availability_mask']['allowed_masks'])==7,'Not seven nonempty combinations')
    accept(57,[path],fields=list(FIELDS),rows=len(c),modality_shapes=[[3,224,224],[12,5000],[100]],
        major_issues=0,notes=['Existing CXR processed_row mapping retained; it is not the current cohort row number.'])


def step58():
    import torch
    from src.data.tri_modal_dataset import TriModalDataset
    torch.set_num_threads(1)
    c,h=verify_lineage();samples=0
    masks=read(CFG/'sample_schema.json')['fields']['availability_mask']['allowed_masks']
    for split in ['train','validation','test']:
        ds=TriModalDataset(split=split,augment=False)
        picks=set([0,len(ds)-1])
        # Explicitly exercise a row after the ECG-driven removals, where offsets differ.
        idx=np.flatnonzero(np.array([r['processed_row'] for r in ds.cxr])!=ds.cohort.index.to_numpy())
        if len(idx): picks.add(int(idx[-1]))
        for i in picks:
            full=ds[i];p=ds.provenance(i)
            check(p['hadm_id']==int(ds.cohort.iloc[i].hadm_id),'Dataset admission mismatch')
            for mask in masks:
                ds.modalities=tuple(m for m,b in zip(MODALITIES,mask) if b)
                v=ds[i];check(v['availability_mask'].tolist()==mask,'Combination mask mismatch')
                for j,m in enumerate(MODALITIES):
                    check(torch.equal(v[m],full[m]) if mask[j] else torch.count_nonzero(v[m]).item()==0,'Missing modality leaked data or available tensor changed')
                check(v['label'].item()==ds.cohort.iloc[i].hospital_expire_flag,'Label mismatch');samples+=1
            ds.modalities=MODALITIES
    train=TriModalDataset(split='train')
    rng=torch.get_rng_state().clone();a=train[0];b=train[0]
    check(torch.equal(a['cxr'],b['cxr']) and torch.equal(rng,torch.get_rng_state()),'Augmentation repeat or RNG preservation failure')
    train.set_epoch(1);check(not torch.equal(a['cxr'],train[0]['cxr']),'Training augmentation did not change with epoch')
    accept(58,[ROOT/'src/data/tri_modal_dataset.py'],tested_combination_samples=samples,cohort_rows=len(c),
        index_alignment='validated against full CXR, ECG and Labs admission-keyed indices',
        partial_combinations=7,major_issues=0,notes=['CXR uses explicit processed_row for deterministic inputs; approved source-320 online augmentation for train only.','No normalization is repeated for processed ECG or Labs.'])


def step59():
    import torch
    from src.data.tri_modal_dataset import TriModalDataset
    from src.data.collate import collate
    torch.set_num_threads(1)
    ds=TriModalDataset(split='validation')
    masks=read(CFG/'sample_schema.json')['fields']['availability_mask']['allowed_masks']
    checks=0
    for mask in masks:
        ds.modalities=tuple(m for m,b in zip(MODALITIES,mask) if b)
        for n in [1,3,16]:
            batch=collate([ds[i] for i in range(n)])
            for m,shape in [('cxr',(n,3,224,224)),('ecg',(n,12,5000)),('labs',(n,100)),('label',(n,)),('availability_mask',(n,3))]:
                check(tuple(batch[m].shape)==shape,'Collate shape changed')
            check(len(batch['sample_id_hash'])==n and len(batch['split'])==n,'Lost identifiers')
            check(batch['availability_mask'].tolist()==[mask]*n,'Mask changed in collate');checks+=1
    accept(59,[ROOT/'src/data/collate.py'],batch_cases=checks,partial_combinations=7,batch_sizes=[1,3,16],mask_width=3,major_issues=0)


def step60():
    import torch
    from torch.utils.data import RandomSampler,SequentialSampler
    from src.data.dataloader_factory import make_dataloader,make_split_loaders,set_loader_epoch
    torch.set_num_threads(1)
    config={'version':'u08_v1','seed':SEED,'batch_size':16,'num_workers':2,
        'modalities':list(MODALITIES),'shuffle':{'train':True,'validation':False,'test':False},
        'drop_last':{'train':False,'validation':False,'test':False},'pin_memory':False,'prefetch_factor':2,
        'persistent_workers':False,'multiprocessing_context':'spawn','in_order':True,
        'augmentation':{'train':'U05 CXRTrainTransform','validation':'none','test':'none'},
        'epoch_update':'Call set_loader_epoch(loader,epoch) before creating its iterator.',
        'sampler':'RandomSampler without replacement for train; SequentialSampler for validation/test',
        'sampler_and_worker_generators':'Separate torch.Generator objects and deterministic seed namespaces',
        'basis':'Batch 16 and two workers reuse the prior successful U05 loader setting; not an optimized training hyperparameter.'}
    save(CFG/'dataloader_config.json',config)
    loaders=make_split_loaders(num_workers=0); summaries=[]
    for split,loader in loaders.items():
        expected=RandomSampler if split=='train' else SequentialSampler
        check(isinstance(loader.sampler,expected),'Wrong split sampler')
        a=list(loader.sampler);set_loader_epoch(loader,0);b=list(loader.sampler)
        check(a==b and sorted(a)==list(range(len(loader.dataset))),'Sampler reproducibility/coverage failure')
        if split=='train': check(a!=list(range(len(a))),'Train order was not shuffled')
        else: check(a==list(range(len(a))),'Evaluation order changed')
        set_loader_epoch(loader,1);other=list(loader.sampler)
        check(other!=a if split=='train' else other==a,'Epoch split-order policy failed')
        set_loader_epoch(loader,0);batch=next(iter(loader))
        check(batch['sample_id_hash']==[loader.dataset.hashes[i] for i in a[:16]],'Batch/sampler order mismatch')
        summaries.append({'split':split,'rows':len(loader.dataset),'batches':len(loader),'shuffle':split=='train','drop_last':loader.drop_last,'last_batch_rows':len(loader.dataset)%16 or 16})
    configured=make_dataloader('validation')
    check(configured.num_workers==2 and not configured.persistent_workers,'Configured worker policy mismatch')
    accept(60,[ROOT/'src/data/dataloader_factory.py',CFG/'dataloader_config.json'],splits=summaries,
        default_workers=2,default_batch_size=16,major_issues=0,
        notes=['Windows uses top-level pickleable functions and spawn; persistent workers disabled so epoch updates cannot become stale.'])


def step61():
    import pickle,torch
    from src.data.tri_modal_dataset import TriModalDataset
    from src.data.cxr_reader import CXRReader
    from src.data.cxr_val_transform import CXRValTransform
    from src.data.ecg_pipeline import ECGReader,raw_values,load_scaler,normalize
    torch.set_num_threads(1)
    c,h=verify_lineage();cr=CXRReader();er=ECGReader();ct=CXRValTransform();es=load_scaler()
    cpos={v:i for i,v in enumerate(c.sample_id)}
    official=pd.read_csv(cr.release/'symile_mimic_data.csv',
        usecols=['subject_id','hadm_id','hospital_expire_flag','admittime','dischtime'])
    check(official.groupby('hadm_id').hospital_expire_flag.nunique().max()==1,'Conflicting source mortality labels')
    official=official.drop_duplicates('hadm_id').set_index('hadm_id')
    labs=pd.read_parquet(ROOT/'03_processed/labs/v1/audit/labs_selected_harmonized.parquet')
    d=pd.read_csv(ROOT/'03_processed/labs/v1/labs_feature_dictionary.csv');ids=d.itemid.tolist()
    labmap=labs.pivot(index='hadm_id',columns='itemid',values='harmonized_value').reindex(c.hadm_id,columns=ids)
    lp=read(ROOT/'03_processed/labs/v1/labs_clipping.json')
    lo=np.array([f['lower_bound'] for f in lp['features']]);hi=np.array([f['upper_bound'] for f in lp['features']])
    with (ROOT/'03_processed/labs/v1/labs_scaler.pkl').open('rb') as f: ls=pickle.load(f)['pipeline']
    rng=np.random.default_rng(SEED);rows=[]
    for split,count in [('train',60),('validation',20),('test',20)]:
        ds=TriModalDataset(split=split,augment=False)
        for i in rng.choice(len(ds),count,replace=False):
            i=int(i);p=ds.provenance(i);v=ds[i];g=cpos[p['sample_id']];source=official.loc[p['hadm_id']]
            check(int(source.subject_id)==p['subject_id'],'Source patient mismatch')
            check(int(source.hospital_expire_flag)==v['label'].item(),'Source mortality label mismatch')
            check(pd.Timestamp(source.admittime)==pd.Timestamp(p['admittime']),'Admission start mismatch')
            cx=ct(cr.read(g,pixels=True))
            ec=normalize(raw_values(er,g),es)
            rv=labmap.loc[p['hadm_id']].to_numpy(dtype=np.float64)
            lv=ls.transform(np.clip(rv,lo,hi).reshape(1,-1))[0].astype(np.float32)
            expected_labs=np.r_[lv,(~np.isnan(rv)).astype(np.float32)]
            okcx=torch.equal(cx,v['cxr']);okec=np.array_equal(ec,v['ecg'].numpy());oklabs=np.array_equal(expected_labs,v['labs'].numpy())
            check(okcx and okec and oklabs,'Independent source recomputation differs from Dataset')
            lr=labs[labs.hadm_id.eq(p['hadm_id'])]
            check(lr.subject_id.eq(p['subject_id']).all() and lr.hours_from_admit.between(0,24).all(),'Labs time/patient mismatch')
            check(pd.Timestamp(lr.charttime.min())==pd.Timestamp(p['labs_first_time']) and pd.Timestamp(lr.charttime.max())==pd.Timestamp(p['labs_completion_time']),'Labs time index mismatch')
            admit=pd.Timestamp(p['admittime']);ch=(pd.Timestamp(p['cxr_time'])-admit).total_seconds()/3600;eh=(pd.Timestamp(p['ecg_time'])-admit).total_seconds()/3600
            check(24<ch<=72 and 0<=eh<=24,'Modality window violation')
            check(pd.Timestamp(p['analysis_anchor'])==max(pd.Timestamp(p[k]) for k in ['cxr_time','ecg_time','labs_completion_time']),'Anchor mismatch')
            rows.append({**p,'local_index':i,'global_cohort_index':g,'cxr_hours_from_admit':ch,'ecg_hours_from_admit':eh,
                'returned_label':v['label'].item(),'official_mortality_label':int(source.hospital_expire_flag),
                'cxr_source_equal':okcx,'ecg_source_equal':okec,'labs_source_equal':oklabs,'time_windows_pass':True,'mismatch_count':0,'status':'PASS'})
    out=INV/'alignment_spotcheck.csv';pd.DataFrame(rows).to_csv(out,index=False,encoding='utf-8-sig')
    accept(61,[out],random_samples=100,split_counts={'train':60,'validation':20,'test':20},
        source_tensor_mismatches=0,admission_label_mismatches=0,time_window_mismatches=0,
        independent_checks=['official CXR NPY plus U05 validation transform','WFDB source plus U06 lead mapping and locked scaler','U07 raw selected values plus locked clipping/scaler','official mortality label'])


def step62():
    import torch,time
    from src.data.dataloader_factory import make_dataloader
    torch.set_num_threads(1);c,h=verify_lineage()
    train=c[c.split.eq('train')];positive=int(train.hospital_expire_flag.sum());negative=len(train)-positive
    check(0<positive<len(train),'Training labels contain only one class')
    weight=negative/positive
    policy={'version':'u08_v1','cohort_sha256':h,'decision_source':'train hospital_expire_flag only',
        'fit_rows':len(train),'positive':positive,'negative':negative,'positive_rate':positive/len(train),
        'recommendation':'BCEWithLogitsLoss(pos_weight=n_negative/n_positive); no weighted sampler',
        'pos_weight':weight,'weighted_sampler':False,'sampler':'shuffle without replacement',
        'reason':'Class weight compensates training imbalance while retaining one visit per admission each epoch; do not also inverse-frequency resample.',
        'validation_test_labels_used_to_choose_strategy':0,
        'implementation_status':'Recommendation/configuration only; no model or loss training in U08',
        'official_source':'https://docs.pytorch.org/docs/2.12/generated/torch.nn.BCEWithLogitsLoss.html'}
    save(CFG/'class_balance_policy.json',policy)
    rows=[];summaries=[]
    for split in ['train','validation','test']:
        loader=make_dataloader(split)
        seen=[];positive_total=0;batch_sizes=[];zero_positive=0;start=time.perf_counter()
        for b,batch in enumerate(loader):
            n=len(batch['label']);pos=int(batch['label'].sum().item())
            seen.extend(batch['sample_id_hash']);positive_total+=pos;batch_sizes.append(n);zero_positive+=int(pos==0)
            rows.append({'record_type':'batch','split':split,'epoch':0,'batch_index':b,'rows':n,'positive':pos,
                'negative':n-pos,'positive_rate':pos/n,'zero_positive_batch':pos==0,
                'strategy_fit_split':'train','training_pos_weight':weight,'weighted_sampler':False})
            if (b+1)%75==0: print(f'CLASS_BALANCE {split} batches={b+1} rows={len(seen)}',flush=True)
        expected=c[c.split.eq(split)]
        check(len(seen)==len(expected) and len(set(seen))==len(expected),'Loader dropped/duplicated admissions')
        check(set(seen)==set(loader.dataset.hashes),'Loader key coverage mismatch')
        check(positive_total==int(expected.hospital_expire_flag.sum()),'Loader label count mismatch')
        if split!='train':check(seen==loader.dataset.hashes,'Evaluation order drift')
        summary={'record_type':'split','split':split,'epoch':0,'batch_index':-1,'rows':len(seen),
            'positive':positive_total,'negative':len(seen)-positive_total,'positive_rate':positive_total/len(seen),
            'zero_positive_batches':zero_positive,'batches':len(batch_sizes),'strategy_fit_split':'train',
            'training_pos_weight':weight,'weighted_sampler':False,'seconds':time.perf_counter()-start}
        rows.append(summary);summaries.append(summary)
        print(f'CLASS_BALANCE {split} complete rows={len(seen)} positives={positive_total} zero_positive_batches={zero_positive}',flush=True)
    out=INV/'class_balance_report.csv';pd.DataFrame(rows).to_csv(out,index=False,encoding='utf-8-sig')
    accept(62,[out,CFG/'class_balance_policy.json'],splits=summaries,train_pos_weight=weight,
        validation_test_strategy_fit_rows=0,full_epoch_rows=6088,
        notes=['Zero-positive batches are recorded, not removed or replaced. Class weighting is a train-only recommendation for later training, not a model run.'])


def capture_loader(loader,limit=None):
    import hashlib,gc
    from src.data.tri_modal_dataset import derive_seed
    output=[];iterator=iter(loader)
    try:
        for batch in iterator:
            for j,key in enumerate(batch['sample_id_hash']):
                record={'sample_id_hash':key,'split':batch['split'][j],'label':float(batch['label'][j]),
                    'mask':batch['availability_mask'][j].tolist(),
                    'augmentation_seed':derive_seed(loader.dataset.seed,loader.dataset.epoch,'cxr_augmentation',key) if getattr(loader.dataset,'augment',False) else None}
                for m in MODALITIES:
                    record[m+'_sha256']=hashlib.sha256(batch[m][j].numpy().tobytes()).hexdigest()
                output.append(record)
                if limit is not None and len(output)>=limit:return output
    finally:
        del iterator;gc.collect()
    return output

def step63():
    import torch,time,inspect
    from src.data.dataloader_factory import make_dataloader,set_loader_epoch
    from src.data.tri_modal_dataset import derive_seed
    from src.utils.seed import seed_worker
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    started=time.perf_counter();summaries=[];comparisons=[]
    for split in ['train','validation','test']:
        a=make_dataloader(split,num_workers=0,epoch=7)
        b=make_dataloader(split,num_workers=2,epoch=7)
        order_a=list(a.sampler);order_b=list(b.sampler)
        check(order_a==order_b,'Worker-dependent sampler order')
        set_loader_epoch(a,7);set_loader_epoch(b,7)
        limit=128 if split=='train' else None
        reference=capture_loader(a,limit);other=capture_loader(b,limit)
        check(len(reference)==len(other),'Worker sample count changed')
        mismatches=sum(x!=y for x,y in zip(reference,other))
        for x,y in zip(reference,other):
            comparisons.append({'split':split,'sample_id_hash':x['sample_id_hash'],
                'order_equal':x['sample_id_hash']==y['sample_id_hash'],
                'cxr_equal':x['cxr_sha256']==y['cxr_sha256'],'ecg_equal':x['ecg_sha256']==y['ecg_sha256'],
                'labs_equal':x['labs_sha256']==y['labs_sha256'],'label_equal':x['label']==y['label'],
                'mask_equal':x['mask']==y['mask'],'augmentation_seed_equal':x['augmentation_seed']==y['augmentation_seed'],
                'cxr_sha256_worker0':x['cxr_sha256'],'cxr_sha256_worker2':y['cxr_sha256']})
        check(mismatches==0,'Outputs differ between worker 0 and worker 2')
        if split!='train':
            check(len(reference)==len(a.dataset),'Evaluation not fully compared')
            check([r['sample_id_hash'] for r in reference]==a.dataset.hashes,'Evaluation order mismatch')
        else:
            set_loader_epoch(a,7);repeat=capture_loader(a,128)
            check(reference==repeat,'Training same-epoch repeat failed')
            set_loader_epoch(a,8);different=capture_loader(a,128)
            check([r['sample_id_hash'] for r in reference]!=[r['sample_id_hash'] for r in different],'Train epoch did not reshuffle')
            # Compare augmentation for the SAME admission, not merely a different first item.
            a.dataset.set_epoch(7);same=a.dataset[0]['cxr'];s7=a.dataset.augmentation_seed(0)
            a.dataset.set_epoch(8);s8=a.dataset.augmentation_seed(0)
            check(s7!=s8 and not torch.equal(same,a.dataset[0]['cxr']),'Same sample augmentation unchanged across epochs')
        summary={'split':split,'workers_compared':[0,2],'sampler_order_compared_rows':len(order_a),
            'tensor_samples_compared':len(reference),'comparison_scope':'128 shuffled training samples' if split=='train' else 'entire evaluation split',
            'tensor_or_metadata_mismatches':mismatches,'augmentation':a.dataset.augment}
        summaries.append(summary);print(f'DETERMINISM {split} PASS samples={len(reference)} sampler_rows={len(order_a)}',flush=True)
    # Probe actual configured Dataset outputs under both worker counts, without
    # manually replacing masks on already-loaded full-combination samples.
    from src.data.collate import collate
    from src.data.tri_modal_dataset import TriModalDataset
    from torch.utils.data import ConcatDataset,Subset,DataLoader
    from src.utils.seed import make_generator
    masks=read(CFG/'sample_schema.json')['fields']['availability_mask']['allowed_masks']
    probes=ConcatDataset([Subset(TriModalDataset(split='validation',
        modalities=tuple(m for m,v in zip(MODALITIES,mask) if v)),[0,1]) for mask in masks])
    a=DataLoader(probes,batch_size=7,shuffle=False,num_workers=0,collate_fn=collate,
        worker_init_fn=seed_worker,generator=make_generator(SEED))
    b=DataLoader(probes,batch_size=7,shuffle=False,num_workers=2,collate_fn=collate,
        worker_init_fn=seed_worker,generator=make_generator(SEED),multiprocessing_context='spawn')
    probe0,probe2=capture_loader(a),capture_loader(b)
    check(probe0==probe2,'Partial combination outputs depend on worker count')
    check([r['mask'] for r in probe0]==[mask for mask in masks for _ in range(2)],'Actual partial masks differ from configuration')
    for j,(x,y) in enumerate(zip(probe0,probe2)):
        comparisons.append({'split':'validation_partial_probe','sample_id_hash':x['sample_id_hash'],
            'combination_index':j//2,'order_equal':x['sample_id_hash']==y['sample_id_hash'],
            'cxr_equal':x['cxr_sha256']==y['cxr_sha256'],'ecg_equal':x['ecg_sha256']==y['ecg_sha256'],
            'labs_equal':x['labs_sha256']==y['labs_sha256'],'label_equal':x['label']==y['label'],
            'mask_equal':x['mask']==y['mask'],'augmentation_seed_equal':True})
    details=AUD/'worker_comparison.csv';pd.DataFrame(comparisons).to_csv(details,index=False,encoding='utf-8-sig')
    result={'step':63,'status':'PASS','splits':summaries,'partial_combinations_checked':7,
        'same_epoch_training_repeat_exact':True,'next_epoch_order_and_same_sample_augmentation_change':True,
        'base_seed':SEED,'epoch_compared':7,'comparison':'SHA256 of each tensor byte sequence plus exact identity, split, label, mask and per-sample seed',
        'persistent_workers':False,'in_order':True,'torch_version':torch.__version__,
        'worker_seed_function':str(Path(inspect.getfile(seed_worker)).relative_to(ROOT)),
        'worker_seed_code_sha256':digest(inspect.getfile(seed_worker)),
        'scope_limit':'Reproducibility is established on this installed Windows/PyTorch/torchvision stack, not across arbitrary library versions or platforms.',
        'elapsed_seconds':time.perf_counter()-started}
    out=INV/'dataloader_determinism.log';save(out,result)
    accept(63,[out,details],splits=summaries,partial_combination_worker_samples=len(probe0),same_epoch_training_repeat_exact=True,
        next_epoch_changes=True,major_issues=0)


def step64():
    import subprocess,sys,xml.etree.ElementTree as ET,inspect,torch
    path=ROOT/'tests/test_dataset.py';xml=AUD/'dataset_tests.xml'
    print('DATASET_TESTS_BEGIN',flush=True)
    run=subprocess.run([sys.executable,'-B','-m','pytest',str(path),'-q','-p','no:cacheprovider',f'--junitxml={xml}'],
        cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
    log=AUD/'dataset_tests.log';log.write_text(run.stdout,encoding='utf-8');print(run.stdout,flush=True)
    check(run.returncode==0,'Dataset unit tests failed; later steps must not run')
    suites=list(ET.parse(xml).getroot().iter('testsuite'))
    tests=sum(int(s.attrib['tests']) for s in suites);failures=sum(int(s.attrib['failures'])+int(s.attrib['errors']) for s in suites)
    skipped=sum(int(s.attrib.get('skipped',0)) for s in suites)
    check(tests>0 and failures==0 and skipped==0,'Incomplete/failed/skipped test suite')
    accept(64,[path,log,xml],tests=tests,failures=failures,skipped=skipped,
        coverage=['shape','dtype','numeric range','7 legal masks and zero placeholders','admission and mortality alignment',
        'patient-exclusive splits','CXR/ECG/Labs time windows','internal Labs missingness','augmentation seeds',
        'sampler coverage','worker comparison evidence','upstream tensor and parameter hashes'],major_issues=0)
    required=[CFG/'sample_schema.json',ROOT/'src/data/tri_modal_dataset.py',ROOT/'src/data/collate.py',
        ROOT/'src/data/dataloader_factory.py',INV/'alignment_spotcheck.csv',INV/'class_balance_report.csv',
        INV/'dataloader_determinism.log',path]
    from torch.utils.data import Dataset,DataLoader,RandomSampler,SequentialSampler,default_collate
    official={}
    for obj in [Dataset,DataLoader,RandomSampler,SequentialSampler,default_collate]:
        source=Path(inspect.getfile(obj));official[obj.__name__]={'source_path':str(source),'sha256':digest(source)}
    save(AUD/'u08_manifest.json',{'unit':'U08','status':'COMPLETE','cohort_sha256':digest(ROOT/'02_cohort/cohort_index_v1.parquet'),
        'required_outputs':{str(p.relative_to(ROOT)):digest(p) for p in required},
        'supporting_configs':{str(p.relative_to(ROOT)):digest(p) for p in [CFG/'dataloader_config.json',CFG/'class_balance_policy.json']},
        'test_results':{'passed':tests,'failed':0,'skipped':0},
        'runner_code_sha256':digest(Path(__file__)),'torch_version':torch.__version__,'official_implementations':official,
        'documentation':['https://docs.pytorch.org/docs/2.12/data.html','https://docs.pytorch.org/docs/2.12/notes/randomness.html'],
        'notes':['CXR processed-row gaps preserved, not compacted incorrectly.',
        'Dataset labels are hospital_expire_flag, not Symile retrieval labels.',
        'Internal Labs 0=missing/1=observed is distinct from whole-modality availability.',
        'Step63 coverage was strengthened to compare actual partial-combination Dataset payloads across workers before step64.',
        'Reproducibility is limited to this tested software/platform stack.'],
        'upstream_data_modified':False,'frozen_cohort_modified':False,'training_performed':False,'U09_started':False})

def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,choices=range(57,65),required=True);a=p.parse_args()
    require_previous(a.step)
    try: globals()[f'step{a.step}']()
    except Exception as exc:
        save(AUD/f'step{a.step}_failure.json',{'status':'FAIL','step':a.step,'error':repr(exc),'next_step_not_started':True})
        raise
if __name__=='__main__': main()
