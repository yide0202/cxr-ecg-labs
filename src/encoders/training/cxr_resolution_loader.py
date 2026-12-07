"""U09/68-only 320 comparison adapter. U05/U08 contracts remain unchanged.

Reuses U08 admission alignment, masks, worker/shuffle seeds and official
torchvision transforms. Only the output spatial resolution differs.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler,SequentialSampler,default_collate
from torchvision import transforms as T
from src.data.tri_modal_dataset import TriModalDataset,derive_seed
from src.data.dataloader_factory import make_dataloader
from src.data.cxr_train_transform import CONFIG
from src.data.cxr_val_transform import CXRValTransform
from src.utils.seed import seed_worker,make_generator
from src.data.features_checks import ROOT

class CXR320Dataset(TriModalDataset):
    def __init__(self,root=ROOT,split='train',seed=20260904,epoch=0,augment=None):
        super().__init__(root,split,('cxr',),seed,epoch,augment)
        self._resolution_transform=None
    def __getstate__(self):
        state=super().__getstate__();state['_resolution_transform']=None;return state
    def __getitem__(self,index):
        i=self._index(index);cx=self.cxr[i]
        a=np.array(self._array(cx['npy_path'])[int(cx['npy_row'])],dtype=np.float32,copy=True)
        if a.shape!=(3,320,320) or not np.isfinite(a).all(): raise ValueError('Invalid source CXR')
        pixels=a*self.std+self.mean
        if pixels.min() < -2e-6 or pixels.max()>1+2e-6: raise ValueError('Inverse normalization range')
        pixels=torch.from_numpy(pixels.clip(0,1))
        if self._resolution_transform is None:
            if self.augment:
                self._resolution_transform=T.Compose([
                    T.RandomResizedCrop((320,320),scale=tuple(CONFIG['crop_scale']),ratio=tuple(CONFIG['crop_ratio']),
                        interpolation=T.InterpolationMode.BILINEAR,antialias=True),
                    T.RandomRotation(tuple(CONFIG['rotation_degrees']),interpolation=T.InterpolationMode.BILINEAR,fill=0),
                    T.ColorJitter(contrast=tuple(CONFIG['contrast'])),T.Normalize(self.mean[:,0,0].tolist(),self.std[:,0,0].tolist())])
            else: self._resolution_transform=CXRValTransform(size=320)
        # DataLoader workers use one CPU intra-op thread. Match that scope for
        # worker=0 too: ColorJitter's grayscale mean otherwise rounds differently.
        # Restore the caller's setting; this adapter is for serial DataLoader calls.
        previous_threads=torch.get_num_threads()
        try:
            if previous_threads!=1: torch.set_num_threads(1)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.augmentation_seed(i))
                cxr=self._resolution_transform(pixels)
        finally:
            if previous_threads!=1: torch.set_num_threads(previous_threads)
        return dict(cxr=cxr,ecg=torch.zeros(12,5000),labs=torch.zeros(100),
            label=torch.tensor(float(self.rows[i]['hospital_expire_flag'])),
            availability_mask=torch.tensor([True,False,False]),sample_id_hash=self.hashes[i],split=self.split)

def collate320(batch):
    out=default_collate(batch);n=len(batch)
    for k,shape in [('cxr',(n,3,320,320)),('ecg',(n,12,5000)),('labs',(n,100)),('label',(n,))]:
        if out[k].shape!=shape or out[k].dtype!=torch.float32 or not torch.isfinite(out[k]).all():
            raise ValueError(f'Invalid 320 comparison {k}')
    if out['availability_mask'].dtype!=torch.bool or not torch.equal(out['availability_mask'],torch.tensor([[1,0,0]]*n,dtype=torch.bool)):
        raise ValueError('Invalid CXR-only mask')
    if out['ecg'].count_nonzero() or out['labs'].count_nonzero(): raise ValueError('Inactive payload not zero')
    if len(set(out['split']))!=1: raise ValueError('Mixed split')
    return out

def make_cxr_loader(config,split):
    if split not in ('train','validation'): raise ValueError('U09 selection forbids test loader')
    augment=config['augmentation'] if split=='train' else False
    if config['resolution']==224:
        return make_dataloader(split,batch_size=config['batch_size'],num_workers=config['num_workers'],
            modalities=('cxr',),seed=config['seed'],augment=augment)
    if config['resolution']!=320: raise ValueError('Unplanned resolution')
    d=CXR320Dataset(split=split,seed=config['seed'],augment=augment)
    sampler=RandomSampler(d,replacement=False,generator=make_generator(derive_seed(d.seed,0,'shuffle',split))) if split=='train' else SequentialSampler(d)
    opts=dict(dataset=d,batch_size=config['batch_size'],sampler=sampler,num_workers=config['num_workers'],
        drop_last=False,collate_fn=collate320,worker_init_fn=seed_worker,
        generator=make_generator(derive_seed(d.seed,0,'workers',split)),persistent_workers=False,pin_memory=False,in_order=True)
    if config['num_workers']: opts.update(multiprocessing_context='spawn',prefetch_factor=2,timeout=120)
    return DataLoader(**opts)
