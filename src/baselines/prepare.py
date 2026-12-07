"""Prepare authorized training inputs for SimMLM or CMF-SMD.

Uses the existing formal feature/cohort layout. It does not extract new
features, fit models, read evaluation patients, or change mask allocation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=['simmlm','cmf'],required=True)
    parser.add_argument('--workdir',type=Path,required=True)
    parser.add_argument('--assets',type=Path,required=True,
                        help='Formal input directory containing 01_inventory and 03_processed')
    args=parser.parse_args()
    root=args.workdir.resolve(); formal=args.assets.resolve(); main_root=formal.parent
    code=Path(__file__).resolve().parent; repository=code.parents[1]
    if root==repository or root.is_relative_to(repository) or repository.is_relative_to(root):
        parser.error('Use a separate working directory outside the code repository')
    if root==formal or root.is_relative_to(formal) or formal.is_relative_to(root):
        parser.error('Working and source input directories must be separate')
    os.environ['TOPIC1_BASELINE_ROOT']=str(root)
    from runtime import SEEDS,COMBINATIONS,check,sha,read,write
    from masks import epoch_masks
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    def copy(source,target,expected=None):
        source,target=Path(source),Path(target)
        check(source.is_file(),'Missing authorized input: '+str(source))
        actual=sha(source)
        if expected:check(actual==expected,'Source identity mismatch: '+str(source))
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():check(sha(target)==actual,'Existing input differs: '+str(target))
        else:shutil.copy2(source,target)

    root.mkdir(parents=True,exist_ok=True)
    registry=read(formal/'01_inventory/input_registry.json')
    cohorts={}
    for split,n in [('train',5416),('validation',418)]:
        source=formal/f'03_processed/{split}/cohort.parquet'
        target=root/f'inputs/cohort/{split}.parquet';copy(source,target)
        d=pd.read_parquet(target)
        check(len(d)==n and d.sample_id_hash.is_unique and d.hadm_id.is_unique,'Cohort count/identity mismatch')
        check(d.split.eq(split).all() and d.hospital_expire_flag.isin([0,1]).all(),'Invalid split or label')
        cohorts[split]=d
    check(not set(cohorts['train'].subject_id)&set(cohorts['validation'].subject_id),'Patient overlap')
    for index,seed in enumerate(SEEDS,1):
        label=f'seed{index:02}';heads={}
        for role,modality,dimension,head in [('C2','cxr',2048,'backbone.fc'),('E0','ecg',320,'head'),('Labs','labs',128,'mlp.output')]:
            manifest=formal/f'03_processed/features/{label}/{role}/manifest.json'
            metadata=read(manifest);source=registry['sources'][label][role]
            check(metadata['source']==source and source['seed']==seed and metadata['feature_dim']==dimension,'Feature provenance mismatch')
            check(metadata['encoder_state_unchanged'] and not metadata['development_cache_reused'],'Unexpected encoder/cache state')
            check(metadata['generation']=='fresh_formal_source_encoder_forward','Unexpected feature generation')
            copy(manifest,root/f'inputs/features/{label}/{modality}/manifest.json')
            for split,n in [('train',5416),('validation',418)]:
                record=metadata['splits'][split]
                check(record['shape']==[n,dimension],'Feature shape metadata mismatch')
                check(record['cohort_sha256']==sha(root/f'inputs/cohort/{split}.parquet'),'Feature cohort mismatch')
                target=root/f'inputs/features/{label}/{modality}/{split}.npy'
                copy(formal/record['path'],target,record['sha256'])
                values=np.load(target,allow_pickle=False,mmap_mode='r')
                check(values.shape==(n,dimension) and values.dtype==np.float32 and np.isfinite(values).all(),'Invalid feature values')
            if args.method=='simmlm':
                checkpoint=main_root/source['checkpoint']
                check(sha(checkpoint)==source['checkpoint_sha256'],'Source classifier checkpoint mismatch')
                state=torch.load(checkpoint,map_location='cpu',weights_only=False)
                check(state['config']==source['actual_config'],'Source classifier config mismatch')
                weight=state['model'][head+'.weight'].detach().clone()
                bias=state['model'][head+'.bias'].detach().clone()
                check(tuple(weight.shape)==(1,dimension) and tuple(bias.shape)==(1,),'Classifier shape mismatch')
                check(torch.isfinite(weight).all() and torch.isfinite(bias).all(),'Nonfinite classifier')
                heads[modality]={'weight':weight,'bias':bias};del state
        if args.method=='simmlm':
            target=root/f'inputs/source_heads/{label}.pt';target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                existing=torch.load(target,weights_only=True)
                check(all(torch.equal(existing[m][k],heads[m][k]) for m in heads for k in heads[m]),'Classifier head copy mismatch')
            else:torch.save(heads,target)

    write('audit/development_input_checks.json',dict(passed=True,test_or_supplementary_read=False,source_encoders_retrained=False,patient_overlap=0,features_count=30,cohorts={split:dict(rows=len(d),patients=int(d.subject_id.nunique()),positives=int(d.hospital_expire_flag.sum()),sha256=sha(root/f'inputs/cohort/{split}.parquet')) for split,d in cohorts.items()}))
    schedule=[]
    for index,seed in enumerate(SEEDS,1):
        for epoch in range(1,51):
            masks,counts=epoch_masks(5416,seed,epoch,'full50')
            path=root/f'inputs/training_masks/seed{index:02}_epoch{epoch:03}.npy'
            path.parent.mkdir(parents=True,exist_ok=True)
            original=formal/f'04_masks/train/full50/{path.name}'
            if original.exists():check(np.array_equal(np.load(original,allow_pickle=False),masks.numpy()),'Existing formal mask differs')
            if path.exists():check(np.array_equal(np.load(path,allow_pickle=False),masks.numpy()),'Prepared mask differs')
            else:
                with path.open('xb') as stream:np.save(stream,masks.numpy(),allow_pickle=False)
            generator=torch.Generator().manual_seed(seed+epoch*100003)
            order=np.concatenate([batch.numpy() for batch in DataLoader(list(range(5416)),batch_size=16,shuffle=True,generator=generator,num_workers=0,drop_last=False)]).astype(np.int64)
            schedule.append(dict(seed=seed,epoch=epoch,path=path.relative_to(root).as_posix(),sha256=sha(path),mask_sha256=hashlib.sha256(masks.numpy().tobytes()).hexdigest(),order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),counts=counts,matched_existing_file=original.exists()))
    write('audit/training_masks_and_orders.json',schedule)
    copy(repository/f'configs/baselines/{args.method}.json',root/f'configs/{args.method}.json')
    write('configs/input_roots.json',dict(source_root=str(main_root)))
    locked=[*code.glob('*.py'),root/f'configs/{args.method}.json',root/'configs/input_roots.json',root/'audit/development_input_checks.json',root/'audit/training_masks_and_orders.json']
    locked.extend(p for p in (root/'inputs').rglob('*') if p.is_file())
    if args.method=='cmf':
        locked.extend(p for p in (repository/'vendor/cmf').rglob('*') if p.is_file())
    lock={'files':{str(path.resolve()):sha(path) for path in sorted(locked)}}
    lockpath=root/f'configs/{args.method}_lock.json';write(lockpath,lock)
    lockpath.with_suffix('.sha256').write_text(sha(lockpath)+'\n',encoding='ascii')
    print(f'Prepared {args.method}: five seeds, train/validation features, 250 fixed mask allocations.')
    print(f'Set TOPIC1_BASELINE_ROOT to {root} before training.')


if __name__=='__main__':
    main()
