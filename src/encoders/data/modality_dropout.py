"""U11 training-only whole-modality dropout; no U12 model changes.

Use set_epoch with the full split's sample keys before batch iteration.
Global assignment is key-indexed, hence independent of batch/worker order.
"""
import numpy as np
import torch
from src.data.tri_modal_dataset import derive_seed
from src.data.mask_generator import COMBINATIONS,MODALITIES,validate_keys,validate_masks

class ModalityDropout:
    def __init__(self,seed=20260904,*,balanced=True,probabilities=None):
        derive_seed(seed,0,'u11_dropout');self.seed=seed;self.balanced=balanced
        p=np.ones(7)/7 if probabilities is None else np.asarray(probabilities,dtype=np.float64)
        if p.shape!=(7,) or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1,rtol=0,atol=1e-12):
            raise ValueError('Expected seven nonnegative probabilities summing to one')
        self.probabilities=p/p.sum();self.lookup=None

    def set_epoch(self,keys,epoch):
        keys=validate_keys(keys);canonical=sorted(keys);n=len(keys)
        rg=np.random.Generator(np.random.PCG64(derive_seed(self.seed,epoch,'u11_training_modality_dropout')))
        if self.balanced:
            expected=n*self.probabilities;counts=np.floor(expected).astype(int)
            fractions=expected-counts
            # Largest-remainder allocation, seeded tie break, exact N assignments.
            tie=rg.random(7);order=np.lexsort((tie,-fractions));counts[order[:n-counts.sum()]]+=1
            choices=rg.permutation(np.repeat(np.arange(7),counts))
        else:
            choices=rg.choice(7,size=n,p=self.probabilities)
        self.lookup={key:np.array([int(c) for c in COMBINATIONS[int(i)]],dtype=np.bool_) for key,i in zip(canonical,choices)}
        self.epoch=epoch
        return self.masks_for(keys)

    def masks_for(self,keys):
        if self.lookup is None: raise RuntimeError('Call set_epoch first')
        keys=validate_keys(keys)
        if any(k not in self.lookup for k in keys): raise ValueError('Sample outside assigned training split')
        return validate_masks(np.stack([self.lookup[k] for k in keys]))

    def __call__(self,batch):
        if set(batch['split'])!={'train'}: raise ValueError('Modality dropout is training-only')
        existing=batch['availability_mask']
        if existing.dtype!=torch.bool or not existing.all(): raise ValueError('Expected complete inputs before controlled dropout')
        mask=torch.as_tensor(self.masks_for(batch['sample_id_hash']),device=existing.device)
        if mask.shape!=existing.shape: raise ValueError('Batch shape mismatch')
        result=dict(batch);result['availability_mask']=mask
        for i,m in enumerate(MODALITIES):
            name=m if m in batch else 'feature_'+m
            x=batch[name]
            if x.shape[0]!=len(mask) or not torch.isfinite(x).all(): raise ValueError('Malformed/nonfinite input')
            result[name]=x.clone().masked_fill(~mask[:,i].reshape((-1,)+(1,)*(x.ndim-1)),0)
        return result
