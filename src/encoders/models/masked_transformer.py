"""Steps 93-94: direct official torch TransformerEncoder with key padding.

One token per observed modality plus CLS. No reconstructed medical inputs,
patch tokens, temporal tokens, label-derived mask, or custom attention kernel.
"""
import torch
from torch import nn
from src.models.modality_embedding import ModalityEmbedding
from src.models.masked_inputs import MaskedInputs,check_availability
from src.models.complete_baselines import CompleteBaseline
from src.models.projection_heads import MODALITIES,RAW_DIMS

class MaskedTransformer(nn.Module):
    def __init__(self,d=128,layers=1,heads=4,dropout=.1,ff_dim=None,mode='masked'):
        super().__init__()
        if d not in (128,256) or layers not in (1,2) or heads not in (4,8) or d%heads:
            raise ValueError('Unregistered backbone dimensions')
        if ff_dim is None: ff_dim=2*d
        if ff_dim!=2*d: raise ValueError('FFN ratio is fixed at two')
        self.type_embedding=ModalityEmbedding(d)
        self.masked_inputs=MaskedInputs(d,mode)
        self.cls_token=nn.Parameter(torch.empty(1,1,d))
        nn.init.trunc_normal_(self.cls_token,std=.02)
        def new_layer():
            return nn.TransformerEncoderLayer(d,heads,dim_feedforward=ff_dim,
                dropout=dropout,activation='relu',batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(new_layer(),num_layers=1,
            norm=nn.LayerNorm(d),enable_nested_tensor=False)
        # Initialize extra layer independently; no identical deep-copied layers.
        if layers==2:
            self.transformer.layers.append(new_layer());self.transformer.num_layers=2
        self.output=nn.Linear(d,1)

    def inputs(self,tokens,availability,modality_ids=None):
        return self.masked_inputs(tokens,availability,self.type_embedding,self.cls_token,modality_ids)

    def forward(self,tokens,availability,modality_ids=None):
        x,key_padding=self.inputs(tokens,availability,modality_ids)
        z=self.transformer(x,src_key_padding_mask=key_padding,is_causal=False)[:,0]
        return self.output(z).reshape(-1)

    @torch.inference_mode()
    def attention_audit(self,tokens,availability,modality_ids=None):
        if self.training: raise ValueError('Attention audit requires eval mode (dropout off)')
        x,kpm=self.inputs(tokens,availability,modality_ids);weights=[]
        for layer in self.transformer.layers:
            q=layer.norm1(x)
            _,w=layer.self_attn(q,q,q,key_padding_mask=kpm,need_weights=True,
                average_attn_weights=False,is_causal=False)
            weights.append(w)
            x=layer(x,src_key_padding_mask=kpm,is_causal=False)
        replay=self.output(self.transformer.norm(x)[:,0]).reshape(-1)
        return torch.stack(weights,1),replay,kpm

class ProposedModel(CompleteBaseline):
    """Reuse strict official encoder initialization and common projections.

Frozen raw encoders only run for actually observed rows. Cached features are
strictly seed-matched before loader construction. Missing content is removed
before Linear projection so NaN placeholders cannot contaminate gradients.
"""
    def __init__(self,config,encoder_sources,*,load_initial=True):
        if config['strategy']!='frozen' or config['family']!='complete_transformer':
            raise ValueError('U12 encoder recipe is frozen')
        super().__init__(config,encoder_sources,load_initial=load_initial)
        del self.cls_token,self.output
        self.fusion=MaskedTransformer(config['embedding_dim'],config['transformer_layers'],
            config['attention_heads'],config['fusion_dropout'],config['transformer_ff_dim'],config['missing_mode'])
        for parameter in self.encoders.parameters(): parameter.requires_grad_(False)
        self.encoders.eval()

    def train(self,mode=True):
        super().train(mode);self.encoders.eval();return self

    def prepare_epoch(self,epoch):
        self.encoders.eval()
        if any(p.requires_grad for p in self.encoders.parameters()): raise ValueError('Frozen encoder became trainable')

    def raw_features(self,batch):
        mask=batch['availability_mask'];check_availability(mask,(len(mask),3))
        results={};cached=any('feature_'+m in batch for m in MODALITIES)
        for i,m in enumerate(MODALITIES):
            observed=mask[:,i];name='feature_'+m if cached else m
            if not bool(observed.any()):
                results[m]=torch.zeros(len(mask),RAW_DIMS[m],device=mask.device,dtype=torch.float32);continue
            if name not in batch: raise ValueError('Observed input is absent: '+m)
            x=batch[name]
            if x.shape[0]!=len(mask) or not bool(torch.isfinite(x[observed]).all()):
                raise ValueError('Malformed observed input: '+m)
            if cached:
                if x.shape!=(len(mask),RAW_DIMS[m]): raise ValueError('Wrong feature width: '+m)
                results[m]=torch.where(observed[:,None],x,torch.zeros_like(x))
            else:
                with torch.no_grad():
                    z=self.encoders[m].backbone(x[observed]) if m=='cxr' else self.encoders[m].features(x[observed])
                if z.shape!=(int(observed.sum()),RAW_DIMS[m]) or not bool(torch.isfinite(z).all()):
                    raise ValueError('Malformed raw encoder output')
                full=z.new_zeros((len(mask),RAW_DIMS[m]));full[observed]=z;results[m]=full
        return results

    def forward(self,batch):
        features=self.projections(self.raw_features(batch))
        tokens=torch.stack([features[m] for m in MODALITIES],dim=1)
        return self.fusion(tokens,batch['availability_mask'])
