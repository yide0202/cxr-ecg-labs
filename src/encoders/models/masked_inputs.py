"""Step 92: explicit availability, not value-inferred missingness.

masked: absent keys/values are excluded from attention normalization.
null: absent content is replaced by a learned NULL representation and can
attend as NULL. Both modes discard absent raw content BEFORE projection.
"""
import torch
from torch import nn

def check_availability(mask,shape):
    if mask.dtype!=torch.bool or tuple(mask.shape)!=tuple(shape):
        raise ValueError('availability_mask must be bool B x S')
    if mask.ndim!=2 or not 1<=mask.shape[1]<=3 or not bool(mask.any(1).all()):
        raise ValueError('At least one true modality is required per sample')

class MaskedInputs(nn.Module):
    def __init__(self,d,mode='masked'):
        super().__init__()
        if mode not in ('masked','null'): raise ValueError('Expected masked or null mode')
        self.d,self.mode=d,mode
        if mode=='null':
            self.null_token=nn.Parameter(torch.empty(1,1,d))
            nn.init.normal_(self.null_token,mean=0.,std=.02)
        else: self.register_parameter('null_token',None)

    def forward(self,tokens,availability,type_embedding,cls_token,modality_ids=None):
        if tokens.ndim!=3 or tokens.shape[-1]!=self.d: raise ValueError('Wrong token shape')
        check_availability(availability,tokens.shape[:2])
        if not bool(torch.isfinite(tokens[availability]).all()): raise ValueError('Nonfinite observed token')
        # torch.where removes absent NaN/Inf; multiplying by zero would not.
        clean=torch.where(availability.unsqueeze(-1),tokens,torch.zeros_like(tokens))
        if self.mode=='null': clean=torch.where(availability.unsqueeze(-1),clean,self.null_token.expand_as(clean))
        typed=type_embedding(clean,modality_ids)
        if self.mode=='masked': typed=typed.masked_fill(~availability.unsqueeze(-1),0.)
        if cls_token.shape!=(1,1,self.d): raise ValueError('Wrong CLS shape')
        x=torch.cat([cls_token.expand(len(tokens),-1,-1),typed],dim=1)
        absent=(~availability) if self.mode=='masked' else torch.zeros_like(availability)
        key_padding=torch.cat([torch.zeros(len(tokens),1,dtype=torch.bool,device=tokens.device),absent],dim=1)
        return x,key_padding
