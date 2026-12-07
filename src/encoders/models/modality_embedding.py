"""Step 91: official torch.nn.Embedding; CXR=0, ECG=1, Labs=2."""
import torch
from torch import nn

MODALITY_ORDER=('cxr','ecg','labs')

class ModalityEmbedding(nn.Module):
    def __init__(self,d):
        super().__init__()
        if d not in (128,256): raise ValueError('Expected registered embedding dimension')
        self.embedding=nn.Embedding(3,d)
        nn.init.normal_(self.embedding.weight,mean=0.,std=.02)

    def forward(self,tokens,modality_ids=None):
        if tokens.ndim!=3 or tokens.shape[-1]!=self.embedding.embedding_dim:
            raise ValueError('Tokens must have shape B x S x d')
        ids=torch.arange(3,device=tokens.device) if modality_ids is None else modality_ids
        if ids.dtype!=torch.long or ids.ndim!=1 or len(ids)!=tokens.shape[1]:
            raise ValueError('Expected one int64 modality id per token position')
        if len(ids)<1 or len(ids)>3 or not bool(((ids>=0)&(ids<3)).all()) or len(ids.unique())!=len(ids):
            raise ValueError('Unknown/duplicate modality id')
        return tokens+self.embedding(ids).unsqueeze(0)
