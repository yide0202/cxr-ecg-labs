"""Topic75: direct torch.nn.Linear projection to d128 or d256."""
from torch import nn
from encoders import DIMS
from runtime import MODALITIES

class ProjectionHeads(nn.ModuleDict):
    def __init__(self,d):
        if d not in (128,256):raise ValueError('Only d128/d256')
        super().__init__({m:nn.Linear(DIMS[m],d) for m in MODALITIES})
