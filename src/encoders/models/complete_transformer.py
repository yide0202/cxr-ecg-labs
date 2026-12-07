"""Versioned U10 Transformer wiring; original frozen implementation is untouched."""
import torch
from torch import nn
from src.models.complete_baselines import CompleteBaseline
from src.models.projection_heads import MODALITIES

class RevisedCompleteTransformer(CompleteBaseline):
    def __init__(self, config, encoder_sources, *, load_initial=True):
        if config['family']!='complete_transformer': raise ValueError('Transformer only')
        depth=config['transformer_layers']
        if type(depth) is not int or depth not in (1,2): raise ValueError('Expected 1 or 2 layers')
        if type(config['norm_first']) is not bool: raise ValueError('norm_first must be bool')
        super().__init__(config,encoder_sources,load_initial=load_initial)
        # Keep original projections, CLS, classifier and first-layer initialization
        # exactly equal across ablations; change only declared mechanisms.
        self.fusion.layers[0].norm_first=config['norm_first']
        if depth==2:
            d=config['embedding_dim']
            second=nn.TransformerEncoderLayer(d_model=d,nhead=config['attention_heads'],
                dim_feedforward=config['transformer_ff_dim'],dropout=config['fusion_dropout'],
                activation='relu',batch_first=True,norm_first=config['norm_first'])
            self.fusion.layers.append(second)
            self.fusion.num_layers=2
        if len(self.fusion.layers)!=depth: raise ValueError('Configuration not applied')
        self.keep_bn_eval=bool(config.get('keep_bn_eval',False))

    def prepare_epoch(self,epoch):
        super().prepare_epoch(epoch)
        if self.keep_bn_eval:
            for encoder in self.encoders.values():
                for layer in encoder.modules():
                    if isinstance(layer,nn.modules.batchnorm._BatchNorm): layer.eval()

    @torch.inference_mode()
    def attention_audit(self,batch):
        self.eval()
        tokens=self.projected_tokens(batch)
        x=torch.stack([tokens[m] for m in MODALITIES],1)
        x=torch.cat([self.cls_token.expand(len(x),-1,-1),x],1)
        weights=[]
        for layer in self.fusion.layers:
            q=layer.norm1(x) if layer.norm_first else x
            _,w=layer.self_attn(q,q,q,need_weights=True,average_attn_weights=False)
            if w.shape!=(len(x),self.config['attention_heads'],4,4): raise ValueError('Wrong attention shape')
            if not torch.isfinite(w).all() or not torch.allclose(w.sum(-1),torch.ones_like(w[...,0]),atol=1e-5):
                raise ValueError('Invalid attention')
            weights.append(w)
            x=layer(x)
        return torch.stack(weights,1)

