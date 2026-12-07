"""Topic U09 CXR: direct official torchvision ResNet50, ImageNet1K V1.

Official implementation: pytorch/vision torchvision/models/resnet.py.
Local glue changes only the mortality output head and the freeze schedule.
Not a claim to reproduce MedFuse's ResNet34 radiology pretraining.
"""
import hashlib
from pathlib import Path
import torch
from torchvision.models import resnet50

WEIGHT_SHA='0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'

class CXRBaseline(torch.nn.Module):
    def __init__(self,weights_path,freeze_epochs=2,freeze_strategy='head_only'):
        super().__init__()
        if freeze_strategy not in ('head_only','layer4_and_head'): raise ValueError('Invalid freeze strategy')
        self.freeze_epochs=freeze_epochs; self.freeze_strategy=freeze_strategy
        weights_path=Path(weights_path)
        if hashlib.sha256(weights_path.read_bytes()).hexdigest()!=WEIGHT_SHA:
            raise ValueError('Official ImageNet weight hash mismatch')
        self.backbone=resnet50(weights=None)
        self.backbone.load_state_dict(torch.load(weights_path,map_location='cpu',weights_only=True),strict=True)
        self.backbone.fc=torch.nn.Linear(self.backbone.fc.in_features,1)

    def forward(self,batch):
        if not batch['availability_mask'][:,0].all(): raise ValueError('CXR baseline requires available CXR')
        return self.backbone(batch['cxr']).flatten()

    def prepare_epoch(self,epoch):
        frozen=epoch<=self.freeze_epochs
        for name,p in self.backbone.named_parameters():
            p.requires_grad=(not frozen or name.startswith('fc.') or
                (self.freeze_strategy=='layer4_and_head' and name.startswith('layer4.')))
        if frozen:
            # Frozen BatchNorm running statistics must not drift during head fitting.
            self.backbone.eval(); self.backbone.fc.train()
            if self.freeze_strategy=='layer4_and_head': self.backbone.layer4.train()
        else: self.backbone.train()
