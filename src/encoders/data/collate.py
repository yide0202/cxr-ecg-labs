"""Step 59: checked wrapper around PyTorch's official default_collate."""
import re
import torch
from torch.utils.data import default_collate
from src.data.features_checks import FIELDS,MODALITIES
SHAPES={'cxr':(3,224,224),'ecg':(12,5000),'labs':(100,)}
def collate(batch):
    if not isinstance(batch,(list,tuple)) or not batch: raise ValueError('Nonempty sample sequence required')
    for sample in batch:
        if not isinstance(sample,dict) or set(sample)!=set(FIELDS): raise ValueError('Sample fields disagree with schema')
        for m in MODALITIES:
            t=sample[m]
            if not isinstance(t,torch.Tensor) or t.dtype!=torch.float32 or tuple(t.shape)!=SHAPES[m]:
                raise ValueError(f'Invalid {m} dtype/shape')
        label=sample['label'];mask=sample['availability_mask']
        if not isinstance(label,torch.Tensor) or label.dtype!=torch.float32 or label.shape!=torch.Size([]) or label.item() not in (0.,1.):
            raise ValueError('Invalid mortality label')
        if not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or tuple(mask.shape)!=(3,) or not mask.any():
            raise ValueError('Invalid modality availability mask')
        if not isinstance(sample['sample_id_hash'],str) or re.fullmatch('[0-9a-f]{64}',sample['sample_id_hash']) is None:
            raise ValueError('Invalid sample hash')
        if sample['split'] not in ('train','validation','test'): raise ValueError('Invalid split')
    if len({s['split'] for s in batch})!=1: raise ValueError('A batch cannot mix splits')
    result=default_collate(batch)
    for j,m in enumerate(MODALITIES):
        values=result[m]
        if not torch.isfinite(values).all(): raise ValueError(f'Nonfinite {m} tensor')
        inactive=~result['availability_mask'][:,j]
        if inactive.any() and torch.count_nonzero(values[inactive]).item()!=0: raise ValueError('Inactive modality has nonzero payload')
    indicator=result['labs'][:,50:]
    if not ((indicator==0)|(indicator==1)).all(): raise ValueError('Invalid Labs internal indicator')
    return result

