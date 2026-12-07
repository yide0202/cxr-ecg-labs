"""U09/69 wrapper around an unmodified, commit-pinned CAVA 1D-ResNet."""
from pathlib import Path
import hashlib
import torch
from torch import nn
from src.models import ribeiro_official

class ECGBaseline(nn.Module):
    def __init__(self,config):
        super().__init__()
        actual=hashlib.sha256(Path(ribeiro_official.__file__).read_bytes()).hexdigest()
        if actual!=config['official_backbone_sha256']:raise ValueError('Official backbone bytes changed')
        channels=config['channels'];lengths=config['sequence_lengths']
        if len(channels)!=len(lengths) or len(channels)!=config['n_blocks']:raise ValueError('Block specification mismatch')
        if config['input_shape']!=[12,5000] or config['pooling']!='temporal_mean':raise ValueError('Input/pooling protocol mismatch')
        self.final_channels,self.final_length=channels[-1],lengths[-1]
        self.backbone=ribeiro_official.ResNet1d(input_dim=(12,5000),
            blocks_dim=list(zip(channels,lengths)),n_classes=0,
            kernel_size=config['kernel_size'],dropout_rate=config['dropout'])
        # The official encoder returns flattened temporal features. Topic reference
        # requests global average pooling; no convolution/residual code is rewritten.
        self.head=nn.Linear(self.final_channels,1)
    def features(self,x):
        if x.ndim!=3 or tuple(x.shape[1:])!=(12,5000):raise ValueError('Expected [batch,12,5000]')
        z=self.backbone(x)
        if z.shape!=(len(x),self.final_channels*self.final_length):raise ValueError('Backbone shape mismatch')
        return z.reshape(len(x),self.final_channels,self.final_length).mean(dim=-1)
    def forward(self,batch):
        m=batch['availability_mask']
        if m.ndim!=2 or m.shape[1]!=3 or not m[:,1].all():raise ValueError('ECG must be available')
        return self.head(self.features(batch['ecg'])).squeeze(-1)

