"""Topic78/93: official PyTorch Pre-LN encoder, 3 modality tokens plus CLS."""
import torch
from torch import nn
from runtime import MODALITIES,check
from projection_heads import ProjectionHeads
from modality_embedding import ModalityEmbedding
from masked_inputs import validate_mask,content_free,token_inputs
from vendor.concat_fusion import ConcatFusionModule
from vendor.attention_fusion import AttentionFusionModule
from vendor.rtdl_official import MLP

class Fusion(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg['d'];self.proposed=cfg['proposed']
        check((d,cfg['layers'],cfg['heads'],cfg['ff_multiplier'],cfg['dropout'],cfg['norm_first'],cfg['strategy'],cfg['initialization'])==(128,2,4,2,.1,True,'frozen','random'),'Final-fit fixed structure/strategy violated')
        check(cfg['missing_mode']=='hard','Only hard mask is authorized for formal U12')
        self.projection=ProjectionHeads(d);self.family=cfg['family'];self.last_weights=None
        if self.family=='concat':
            self.fusion=ConcatFusionModule();self.head=MLP(d_in=3*d,d_out=1,n_blocks=1,d_block=d,dropout=cfg['dropout'])
        elif self.family=='weighted':
            self.fusion=AttentionFusionModule({m:d for m in MODALITIES},d);self.head=nn.Linear(d,1)
        elif self.family=='transformer':
            self.cls_token=nn.Parameter(torch.zeros(1,1,d));nn.init.trunc_normal_(self.cls_token,std=.02)
            def layer():return nn.TransformerEncoderLayer(d,cfg['heads'],dim_feedforward=2*d,
                dropout=cfg['dropout'],activation='relu',batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(layer(),1,norm=nn.LayerNorm(d),enable_nested_tensor=False)
            # Avoid identical cloned initialization in multi-layer TransformerEncoder.
            for _ in range(1,cfg['layers']):self.encoder.layers.append(layer())
            self.encoder.num_layers=cfg['layers'];self.head=nn.Linear(d,1)
        else:raise ValueError('Unknown fusion')
        if self.proposed:
            check(self.family=='transformer','Only Transformer can use U12 mechanisms')
            self.type_embedding=ModalityEmbedding(d)
            self.null_token=nn.Parameter(torch.zeros(1,1,d))
            nn.init.normal_(self.null_token,std=.02)
            self.null_token.requires_grad_(cfg['missing_mode']=='null')

    def forward_tokens(self,tokens,mask,ids=None,return_attention=False):
        ids=torch.arange(3,device=tokens.device) if ids is None else ids
        validate_mask(mask,len(tokens),len(ids))
        if self.proposed:
            tokens,padding=token_inputs(tokens,mask,ids,self.type_embedding,self.null_token,self.cfg['missing_mode'])
        else:
            check(mask.all().item() and len(ids)==3,'Complete model requires all three tokens')
            padding=torch.zeros_like(mask)
        tokens=torch.cat([self.cls_token.expand(len(tokens),-1,-1),tokens],1)
        padding=torch.cat([torch.zeros(len(tokens),1,dtype=torch.bool,device=tokens.device),padding],1)
        weights=[]
        if return_attention:
            x=tokens
            for layer in self.encoder.layers:
                q=layer.norm1(x)
                _,w=layer.self_attn(q,q,q,key_padding_mask=padding,need_weights=True,average_attn_weights=False)
                weights.append(w)
                x=layer(x,src_key_padding_mask=padding)
            z=self.encoder.norm(x)
        else:z=self.encoder(tokens,src_key_padding_mask=padding)
        logits=self.head(z[:,0]).flatten()
        return (logits,weights,padding) if return_attention else logits

    def forward(self,features,mask=None):
        n=len(features['cxr']);device=features['cxr'].device
        mask=torch.ones(n,3,dtype=torch.bool,device=device) if mask is None else mask
        validate_mask(mask,n)
        check(self.proposed or mask.all().item(),'Complete input mask violated')
        z={m:self.projection[m](content_free(features[m],mask[:,i]) if self.proposed else features[m]) for i,m in enumerate(MODALITIES)}
        if self.family=='transformer':return self.forward_tokens(torch.stack([z[m] for m in MODALITIES],1),mask)
        if self.family=='weighted':
            self.last_weights=self.fusion.attention(torch.cat([z[m] for m in sorted(z)],-1)).detach()
            check(torch.isfinite(self.last_weights).all().item(),'Invalid fusion weight')
            check(torch.allclose(self.last_weights.sum(-1),torch.ones(n,device=device),atol=1e-6),'Fusion weights do not sum to 1')
        return self.head(self.fusion(z)).flatten()

    def inherit_complete(self,state):
        raise RuntimeError('Fusion inheritance forbidden in fixed final fitting')

class CompleteModel(nn.Module):
    def __init__(self,cfg,encoders=None):
        super().__init__();self.cfg=cfg;self.encoders=encoders;self.fusion=Fusion(cfg)
    def forward(self,batch,mask=None):
        if self.encoders is None:features={m:batch[m] for m in MODALITIES}
        else:features={m:self.encoders[m](batch[m]) for m in MODALITIES}
        return self.fusion(features,mask)
    def prepare_epoch(self,epoch):
        self.train();scopes={m:'frozen' for m in MODALITIES}
        check(self.cfg['strategy']=='frozen','Unfreezing forbidden in fixed final fitting')
        if self.encoders is not None:
            for m,e in self.encoders.items():e.prepare(scopes[m])
        return scopes
