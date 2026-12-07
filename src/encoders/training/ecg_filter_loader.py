"""Step70 only: optional U06 filter before locked normalization; no test cache."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from src.data.dataloader_factory import make_dataloader
from src.data.tri_modal_dataset import sample_hash
from src.data.features_checks import ROOT
from src.training.trainer import write_json

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def prepare_filter_cache(config,run):
    if config['filter_mode']=='none':return None
    if config['step']!=70 or config['filter_mode']!='bandpass':raise ValueError('Filter outside step70 scope')
    gate=json.loads((ROOT/'01_inventory/u09/step69_acceptance.json').read_text())
    if gate['status']!='PASS':raise RuntimeError('Step69 not accepted')
    from src.data.ecg_pipeline import ECGReader,raw_values,load_scaler,apply_filter,normalize
    from src.data.ecg_batch_read import ordered_prefetch
    import yaml
    reader=ECGReader();scaler=load_scaler()
    cfg=yaml.safe_load((ROOT/'03_processed/ecg/v1/ecg_filter_config.yaml').read_text())
    indices=np.flatnonzero(reader.cohort.split.isin(['train','validation']).to_numpy())
    path=run/'ecg_filtered_train_validation.npy';index_path=run/'ecg_filtered_index.parquet'
    meta_path=run/'ecg_filter_cache_manifest.json'
    if meta_path.exists():
        meta=json.loads(meta_path.read_text())
        if meta['cohort_sha256']!=config['cohort_sha256'] or meta['filter_config_sha256']!=config['filter_config_sha256'] or meta['normalization_sha256']!=config['normalization_sha256']:raise ValueError('Filter cache lineage mismatch')
        if digest(path)!=meta['tensor_sha256'] or digest(index_path)!=meta['index_sha256']:raise ValueError('Filter cache hash mismatch')
        return meta
    if path.exists() or index_path.exists() or path.with_suffix('.partial.npy').exists():raise FileExistsError('Incomplete cache must not be overwritten')
    if shutil.disk_usage(run).free-len(indices)*12*5000*4<30*1024**3:raise RuntimeError('Insufficient disk headroom')
    partial=path.with_suffix('.partial.npy')
    cache=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(indices),12,5000))
    rows=[];lo=float('inf');hi=-float('inf')
    for j,(i,raw) in enumerate(ordered_prefetch(lambda i:raw_values(reader,i),indices)):
        y=normalize(apply_filter(raw,'bandpass',cfg),scaler)
        if y.shape!=(12,5000) or not np.isfinite(y).all():raise ValueError('Invalid filtered waveform')
        cache[j]=y;lo=min(lo,float(y.min()));hi=max(hi,float(y.max()))
        r=reader.rows[i];rows.append(dict(sample_id_hash=sample_hash(r['sample_id']),split=r['split'],cache_row=j))
        if (j+1)%1000==0:print(json.dumps({'filter_cache_rows':j+1,'total':len(indices)}),flush=True)
    cache.flush();del cache;partial.rename(path)
    index=pd.DataFrame(rows)
    if index.sample_id_hash.duplicated().any() or not index.split.isin(['train','validation']).all():raise ValueError('Invalid filter-cache keys')
    index.to_parquet(index_path,index=False)
    meta=dict(status='PASS',rows=len(indices),splits=index.groupby('split').size().to_dict(),test_rows=0,
        cohort_sha256=config['cohort_sha256'],filter_config_sha256=config['filter_config_sha256'],
        normalization_sha256=config['normalization_sha256'],mode='bandpass',
        processing='Official WFDB physical mV -> U06 SciPy sosfiltfilt -> frozen U06 train-only StandardScaler',
        shape=[len(indices),12,5000],dtype='float32',minimum=lo,maximum=hi,
        tensor_sha256=digest(path),index_sha256=digest(index_path),statistics_refitted=False,
        original_data_modified=False)
    write_json(meta_path,meta);return meta

class FilteredECGDataset(Dataset):
    def __init__(self,base,run):
        self.base=base;self.cohort=base.cohort;self.seed=base.seed;self.split=base.split
        self.path=Path(run)/'ecg_filtered_train_validation.npy';self.cache=None
        ix=pd.read_parquet(Path(run)/'ecg_filtered_index.parquet')
        rows=ix[ix.split.eq(self.split)].set_index('sample_id_hash')
        if set(rows.index)!=set(base.hashes) or not rows.index.is_unique:raise ValueError('Filter cache/loader keys differ')
        self.positions=rows.loc[base.hashes,'cache_row'].to_numpy()
    def __len__(self):return len(self.base)
    def set_epoch(self,epoch):self.base.set_epoch(epoch)
    def __getstate__(self):
        s=self.__dict__.copy();s['cache']=None;return s
    def __getitem__(self,i):
        item=self.base[i]
        if self.cache is None:self.cache=np.load(self.path,mmap_mode='r',allow_pickle=False)
        x=np.array(self.cache[int(self.positions[i])],copy=True)
        if x.shape!=(12,5000) or not np.isfinite(x).all():raise ValueError('Invalid filter cache data')
        item['ecg']=torch.from_numpy(x)
        return item

def make_ecg_loader(config,split,run=None):
    if split not in ['train','validation'] or config['test_access']:raise ValueError('U09 ECG test access forbidden')
    base=make_dataloader(split,batch_size=config['batch_size'],num_workers=config['num_workers'],
        modalities=['ecg'],seed=config['seed'],augment=False,drop_last=False)
    if config['filter_mode']=='none':return base
    if config['filter_mode']!='bandpass' or run is None:raise ValueError('Invalid optional filter request')
    ds=FilteredECGDataset(base.dataset,run)
    options=dict(dataset=ds,batch_size=base.batch_size,sampler=base.sampler,shuffle=False,
        num_workers=base.num_workers,drop_last=False,collate_fn=base.collate_fn,
        worker_init_fn=base.worker_init_fn,generator=base.generator,pin_memory=base.pin_memory,
        persistent_workers=False,in_order=True)
    if base.num_workers:options.update(multiprocessing_context='spawn',prefetch_factor=base.prefetch_factor,timeout=120)
    return DataLoader(**options)

