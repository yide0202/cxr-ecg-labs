"""Step 60: official PyTorch samplers/DataLoader with split-safe defaults."""
from pathlib import Path
from torch.utils.data import DataLoader,RandomSampler,SequentialSampler
from src.utils.seed import seed_worker,make_generator
from src.data.tri_modal_dataset import derive_seed
from src.data.tri_modal_dataset_temporal import TriModalDatasetG3 as TriModalDataset
from src.data.collate import collate
from src.data.features_checks import ROOT,read

def make_dataloader(split,root=ROOT,*,batch_size=None,num_workers=None,modalities=None,
                    seed=None,epoch=0,augment=None,drop_last=None):
    config=read(Path(root)/'05_configs/dataloader_config.json')
    batch_size=config['batch_size'] if batch_size is None else batch_size
    num_workers=config['num_workers'] if num_workers is None else num_workers
    modalities=config['modalities'] if modalities is None else modalities
    seed=config['seed'] if seed is None else seed
    drop_last=config['drop_last'][split] if drop_last is None else drop_last
    for value,name,minimum in [(batch_size,'batch_size',1),(num_workers,'num_workers',0)]:
        if not isinstance(value,int) or isinstance(value,bool) or value<minimum: raise ValueError(f'Invalid {name}')
    if not isinstance(drop_last,bool): raise TypeError('drop_last must be bool')
    if split!='train' and drop_last: raise ValueError('Evaluation may not discard the final batch')
    dataset=TriModalDataset(root,split,modalities,seed,epoch,augment)
    sampler=(RandomSampler(dataset,replacement=False,generator=make_generator(derive_seed(seed,epoch,'shuffle',split)))
             if split=='train' else SequentialSampler(dataset))
    options=dict(dataset=dataset,batch_size=batch_size,sampler=sampler,shuffle=False,
        num_workers=num_workers,drop_last=drop_last,collate_fn=collate,worker_init_fn=seed_worker,
        generator=make_generator(derive_seed(seed,epoch,'workers',split)),pin_memory=config['pin_memory'],
        persistent_workers=False,in_order=True)
    if num_workers:
        options.update(multiprocessing_context='spawn',prefetch_factor=config['prefetch_factor'],timeout=120)
    return DataLoader(**options)

def make_split_loaders(root=ROOT,**kwargs):
    return {s:make_dataloader(s,root,**kwargs) for s in ('train','validation','test')}

def set_loader_epoch(loader,epoch):
    """Call before iter(loader), never while an iterator is active."""
    dataset=loader.dataset;dataset.set_epoch(epoch)
    loader.generator.manual_seed(derive_seed(dataset.seed,epoch,'workers',dataset.split))
    if isinstance(loader.sampler,RandomSampler):
        loader.sampler.generator.manual_seed(derive_seed(dataset.seed,epoch,'shuffle',dataset.split))
