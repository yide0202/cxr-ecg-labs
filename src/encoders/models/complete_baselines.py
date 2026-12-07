"""U10 glue around existing official encoders, Meta fusion and PyTorch Transformer.

Meta fusion source is imported byte-for-byte from its pinned inventory copy.
Only task wiring, CLS token, mortality output and freeze lifecycle are local glue.
No missing-token/type embedding, distillation or modality dropout is introduced.
"""
import hashlib, importlib.util
from pathlib import Path
import torch
from torch import nn
from src.data.features_checks import ROOT
from src.models.projection_heads import ProjectionHeads, MODALITIES, RAW_DIMS
from src.models.rtdl_official import MLP
from src.training.unimodal_locked import build_model

META_COMMIT = 'e54f602d1cb33f8a5deb3540955271c4223f7c9c'

def official_fusion(name, expected_sha):
    path = ROOT / '01_inventory/u10/official_sources' / (name + '.py')
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError('Pinned official fusion source changed')
    spec = importlib.util.spec_from_file_location('topic_u10_official_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

class CompleteBaseline(nn.Module):
    def __init__(self, config, encoder_sources, *, load_initial=True):
        super().__init__()
        self.config = dict(config)
        self.encoder_sources = encoder_sources
        self.encoders = nn.ModuleDict()
        for modality in MODALITIES:
            source = encoder_sources[modality]
            model = build_model(modality, source['config'])
            if load_initial:
                path = ROOT / source['checkpoint']
                if hashlib.sha256(path.read_bytes()).hexdigest() != source['checkpoint_sha256']:
                    raise ValueError('Initial checkpoint changed: ' + modality)
                state = torch.load(path, map_location='cpu', weights_only=False)
                model.load_state_dict(state['model'], strict=True)
            # Remove only the original mortality heads AFTER strict source loading.
            if modality == 'cxr': model.backbone.fc = nn.Identity()
            elif modality == 'ecg': model.head = nn.Identity()
            else: model.mlp.output = None
            self.encoders[modality] = model
        d = config['embedding_dim']
        self.projections = ProjectionHeads(d)
        family = config['family']
        if family == 'complete_concat':
            module = official_fusion('concat_fusion', config['official_fusion_hashes']['concat_fusion.py'])
            self.fusion = module.ConcatFusionModule()
            self.output = MLP(d_in=3*d, d_out=1, n_blocks=1,
                              d_block=d, dropout=config['fusion_dropout'])
        elif family == 'weighted_fusion':
            module = official_fusion('attention_fusion', config['official_fusion_hashes']['attention_fusion.py'])
            # The official module learns PER-SAMPLE softmax weights and its own
            # linear projections after the common U10/75 projections.
            self.fusion = module.AttentionFusionModule({m: d for m in MODALITIES}, d)
            self.output = nn.Linear(d, 1)
        elif family == 'complete_transformer':
            self.cls_token = nn.Parameter(torch.empty(1, 1, d))
            nn.init.trunc_normal_(self.cls_token, std=.02)
            layer = nn.TransformerEncoderLayer(d_model=d, nhead=config['attention_heads'],
                dim_feedforward=config['transformer_ff_dim'], dropout=config['fusion_dropout'],
                activation='relu', batch_first=True, norm_first=False)
            self.fusion = nn.TransformerEncoder(layer, num_layers=1, norm=nn.LayerNorm(d),
                                               enable_nested_tensor=False)
            self.output = nn.Linear(d, 1)
        else:
            raise ValueError('Unknown complete-input family')

    def raw_features(self, batch):
        mask = batch['availability_mask']
        if mask.ndim != 2 or mask.shape[1] != 3 or not bool(mask.all()):
            raise ValueError('U10 requires complete three-modality inputs')
        if 'feature_cxr' in batch:
            if self.config['strategy'] != 'frozen':
                raise ValueError('Cached features cannot be used for encoder fine-tuning')
            result = {m: batch['feature_' + m] for m in MODALITIES}
        else:
            result = {'cxr': self.encoders['cxr'].backbone(batch['cxr']),
                      'ecg': self.encoders['ecg'].features(batch['ecg']),
                      'labs': self.encoders['labs'].features(batch['labs'])}
        for m, value in result.items():
            if value.shape != (len(mask), RAW_DIMS[m]) or not torch.isfinite(value).all():
                raise ValueError('Invalid encoder embedding: ' + m)
        return result

    def projected_tokens(self, batch):
        return self.projections(self.raw_features(batch))

    def forward(self, batch):
        tokens = self.projected_tokens(batch)
        if self.config['family'] == 'complete_transformer':
            x = torch.stack([tokens[m] for m in MODALITIES], dim=1)
            x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1)
            z = self.fusion(x)[:, 0]
        else:
            z = self.fusion(tokens)
        logits = self.output(z).reshape(-1)
        if logits.shape != (len(batch['availability_mask']),):
            raise ValueError('Mortality output shape drift')
        return logits

    def prepare_epoch(self, epoch):
        strategy = self.config['strategy']
        frozen = strategy == 'frozen' or (strategy == 'staged' and epoch <= self.config['freeze_epochs'])
        for encoder in self.encoders.values():
            for parameter in encoder.parameters(): parameter.requires_grad_(not frozen)
            # Frozen BN statistics and ECG/Labs dropout remain in eval mode.
            encoder.eval() if frozen else encoder.train()

    @torch.inference_mode()
    def weighted_coefficients(self, batch):
        if self.config['family'] != 'weighted_fusion': raise ValueError('Not weighted fusion')
        self.eval()
        tokens = self.projected_tokens(batch)
        weights = self.fusion.attention(torch.cat([tokens[m] for m in sorted(tokens)], dim=-1))
        if not torch.isfinite(weights).all() or not torch.allclose(weights.sum(-1), torch.ones(len(weights), device=weights.device), atol=1e-6):
            raise ValueError('Invalid learned modality weights')
        return weights

    @torch.inference_mode()
    def attention_audit(self, batch):
        if self.config['family'] != 'complete_transformer': raise ValueError('Not Transformer')
        self.eval()
        tokens = self.projected_tokens(batch)
        x = torch.stack([tokens[m] for m in MODALITIES], dim=1)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1)
        # Use the SAME official first-layer MHA, with weight return enabled for
        # audit only. Production TransformerEncoderLayer keeps need_weights=False.
        layer = self.fusion.layers[0]
        _, weights = layer.self_attn(x, x, x, need_weights=True, average_attn_weights=False)
        expected = (len(x), self.config['attention_heads'], 4, 4)
        if tuple(weights.shape) != expected or not torch.isfinite(weights).all():
            raise ValueError('Invalid attention shape/numerics')
        if not torch.allclose(weights.sum(-1), torch.ones_like(weights[..., 0]), atol=1e-5):
            raise ValueError('Attention rows do not sum to one')
        return weights
