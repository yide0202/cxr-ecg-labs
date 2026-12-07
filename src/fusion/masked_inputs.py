"""Topic92: discard unavailable content before projection and mask attention keys."""
import torch

def validate_mask(mask,batch,count=3):
    if mask.dtype!=torch.bool or mask.shape!=(batch,count):raise ValueError('Expected bool availability [B,K]')
    if not mask.any(1).all():raise ValueError('All-missing samples are forbidden')

def content_free(x,present):
    return torch.where(present[:,None],x,torch.zeros_like(x))

def token_inputs(projected,mask,ids,embedding,null_token,mode):
    validate_mask(mask,len(projected),len(ids))
    types=embedding(ids).unsqueeze(0)
    if mode=='hard':
        tokens=torch.where(mask[:,:,None],projected+types,torch.zeros_like(projected))
        padding=~mask
    elif mode=='null':
        tokens=torch.where(mask[:,:,None],projected,null_token.expand_as(projected))+types
        padding=torch.zeros_like(mask)
    else:raise ValueError('Unknown missing-token mode')
    return tokens,padding
