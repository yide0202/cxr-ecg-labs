"""Strict loading of pinned official backbones; embeddings never use probabilities."""
from runtime import *
import torch
from torch import nn
from torchvision.models import resnet50
from vendor.ribeiro_official import ResNet1d
from vendor.rtdl_official import MLP

DIMS={'cxr':2048,'ecg':320,'labs':128}

class SourceEncoder(nn.Module):
    def __init__(self, source, modality):
        super().__init__(); self.modality=modality
        cfg=source['actual_config']; path=MAIN/source['checkpoint']
        check(sha(path)==source['checkpoint_sha256'],'Source checkpoint hash changed')
        # These locally produced trusted trainer files contain model/optimizer and
        # train/validation history, not a test-evaluation payload.
        state=torch.load(path,map_location='cpu',weights_only=False)
        check(state['config']==cfg,'Checkpoint and registered config disagree: '+str(path))
        if modality=='cxr':
            self.backbone=resnet50(weights=None); self.backbone.fc=nn.Linear(2048,1)
        elif modality=='ecg':
            self.backbone=ResNet1d(input_dim=(12,5000),blocks_dim=list(zip(cfg['channels'],cfg['sequence_lengths'])),
                n_classes=0,kernel_size=cfg['kernel_size'],dropout_rate=cfg['dropout'])
            self.head=nn.Linear(320,1)
        elif modality=='labs':
            self.mlp=MLP(d_in=100,d_out=1,n_blocks=cfg['hidden_layers'],d_block=cfg['hidden_dim'],dropout=cfg['dropout'])
        else: raise ValueError('Unknown encoder')
        self.load_state_dict(state['model'],strict=True)
        if modality=='cxr':
            self.output_head=self.backbone.fc; self.backbone.fc=nn.Identity()
        elif modality=='ecg':
            self.output_head=self.head; del self.head
        else:
            self.output_head=self.mlp.output; self.mlp.output=None
        self.source=source; self.requires_grad_(False); self.eval()

    def forward(self,x):
        if self.modality=='cxr': z=self.backbone(x)
        elif self.modality=='ecg': z=self.backbone(x).reshape(len(x),320,8).mean(-1)
        else:z=self.mlp(x)
        check(z.shape==(len(x),DIMS[self.modality]),'Pre-classifier feature shape mismatch')
        check(torch.isfinite(z).all().item(),'Nonfinite encoder embedding')
        return z

    def prediction(self,x): return self.output_head(self(x)).flatten()

    def prepare(self,train_scope):
        check(train_scope=='frozen','Formal final fit does not permit encoder unfreezing')
        self.requires_grad_(False); self.eval()
        if train_scope=='all':
            self.train()
            for name,p in self.named_parameters(): p.requires_grad_(not name.startswith('output_head.'))
        elif train_scope=='layer4':
            check(self.modality=='cxr','Only CXR permits layer4 scope')
            self.backbone.layer4.train(); self.backbone.layer4.requires_grad_(True)
        elif train_scope!='frozen': raise ValueError('Unknown training scope')
        self.output_head.eval(); self.output_head.requires_grad_(False)

    def scoped_digest(self,scope='all'):
        h=hashlib.sha256()
        for name,t in self.state_dict().items():
            if scope=='exclude_layer4' and name.startswith('backbone.layer4.'):continue
            h.update(name.encode()); h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

def sources_for(cxr,seed):
    label=f'seed{SEEDS.index(seed)+1:02}'
    registered=read(ROOT/'01_inventory/input_registry.json')['sources'][label]
    return {m:registered[role] for m,role in [('cxr',cxr),('ecg','E0'),('labs','Labs')]}

def build_encoders(cxr,seed):
    return nn.ModuleDict({m:SourceEncoder(s,m) for m,s in sources_for(cxr,seed).items()})
