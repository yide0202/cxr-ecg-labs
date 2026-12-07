"""U09 Labs: directly call the SHA-pinned official RTDL MLP; no custom MLP blocks."""
from pathlib import Path
import hashlib,inspect
import torch
from torch import nn
from torchvision.ops import sigmoid_focal_loss
from src.models.rtdl_official import MLP

class LabsBaseline(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=dict(config)
        p=Path(__file__).with_name('rtdl_official.py')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=config['official_mlp_sha256']:raise ValueError('Official MLP changed')
        if config['input_shape']!=[100] or config['hidden_layers']+1!=config['total_linear_layers'] or config['total_linear_layers'] not in [2,3]:
            raise ValueError('Labs MLP must have 100 inputs and 2-3 affine layers including the output')
        self.mlp=MLP(d_in=100,d_out=1,n_blocks=config['hidden_layers'],d_block=config['hidden_dim'],dropout=config['dropout'])
    def features(self,x):
        if x.ndim!=2 or x.shape[1]!=100:raise ValueError('Expected B x 100 Labs')
        for block in self.mlp.blocks:x=block(x)
        return x
    def forward(self,batch):
        x=batch['labs']
        if x.ndim!=2 or x.shape[1]!=100:raise ValueError('Expected B x 100 Labs')
        if batch['availability_mask'].shape!=(len(x),3) or not batch['availability_mask'][:,2].all():raise ValueError('Labs unavailable')
        return self.mlp(x).reshape(-1)

class OfficialFocalLoss(nn.Module):
    def __init__(self,config):
        super().__init__();self.alpha=config['focal_alpha'];self.gamma=config['focal_gamma']
        raw=Path(inspect.getsourcefile(sigmoid_focal_loss)).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=config['focal_runtime_sha256']:raise ValueError('Official focal runtime changed')
    def forward(self,logits,labels):
        return sigmoid_focal_loss(logits,labels,alpha=self.alpha,gamma=self.gamma,reduction='mean')
