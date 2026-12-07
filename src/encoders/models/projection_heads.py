"""U10/75: official torch.nn.Linear projections; no new encoder implementation."""
import torch
from torch import nn

MODALITIES = ('cxr', 'ecg', 'labs')
RAW_DIMS = {'cxr': 2048, 'ecg': 320, 'labs': 128}

class ProjectionHeads(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        if d not in (128, 256):
            raise ValueError('Topic U10 permits d=128 or 256')
        self.d = d
        self.heads = nn.ModuleDict({m: nn.Linear(RAW_DIMS[m], d) for m in MODALITIES})

    def forward(self, features):
        if set(features) != set(MODALITIES):
            raise ValueError('All three encoder features are required')
        tokens = {}
        for modality in MODALITIES:
            x = features[modality]
            if x.ndim != 2 or x.shape[1] != RAW_DIMS[modality]:
                raise ValueError('Unexpected raw embedding: ' + modality)
            tokens[modality] = self.heads[modality](x)
        if len({tuple(t.shape) for t in tokens.values()}) != 1:
            raise ValueError('Projected token shapes differ')
        return tokens
