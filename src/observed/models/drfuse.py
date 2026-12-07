"""Fixed U13 style adaptations of pinned author code; frozen feature inputs only.

Sources: 00_sources/u13/U13_OFFICIAL_SOURCE_AND_ADAPTATION_NOTE.md.
No dataset, checkpoint, metrics, training loop, or test-split access occurs here.
"""
import itertools
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from runtime import MODALITIES
from vendor.rtdl_official import MLP

DIMS = {'cxr': 2048, 'ecg': 320, 'labs': 128}


def validate_inputs(features, mask):
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim != 2 or mask.shape[1] != 3:
        raise ValueError('U13 availability_mask must be bool[B,3] in CXR/ECG/Labs order')
    if len(mask) == 0 or not mask.any(dim=1).all():
        raise ValueError('U13 requires a nonempty batch and at least one modality per sample')
    safe = {}
    for index, modality in enumerate(MODALITIES):
        value = features[modality]
        if value.shape != (len(mask), DIMS[modality]) or not value.is_floating_point() or value.device != mask.device:
            raise ValueError('Invalid frozen feature interface: ' + modality)
        # Remove absent content BEFORE a learned projection, including NaN/Inf sentinels.
        safe[modality] = torch.where(mask[:, index:index+1], value, torch.zeros_like(value))
        if not torch.isfinite(safe[modality]).all():
            raise ValueError('Nonfinite available feature: ' + modality)
    return safe


def differentiable_zero(*values):
    # Empty selection stays zero even if excluded tensor entries were nonfinite.
    return sum(value.reshape(-1)[:0].sum() for value in values)


def masked_mean(values, valid):
    if values.ndim != 1 or valid.dtype != torch.bool or valid.shape != values.shape:
        raise ValueError('masked_mean expects one scalar per row and a boolean row mask')
    selected = values[valid]
    return selected.mean() if len(selected) else selected.sum()


class CombinationSpecific(nn.Module):
    """One predeclared combination: present Linear128 projections plus official RTDL MLP."""
    def __init__(self, code):
        super().__init__()
        if code not in ('001', '010', '100', '011', '101', '110', '111'):
            raise ValueError('A nonempty fixed three-bit combination is required')
        self.code = code
        self.present = tuple(modality for modality, bit in zip(MODALITIES, code) if bit == '1')
        self.projection = nn.ModuleDict({modality: nn.Linear(DIMS[modality], 128) for modality in self.present})
        self.head = MLP(d_in=128 * len(self.present), d_out=1, n_blocks=1, d_block=128, dropout=.1)

    def forward(self, features, mask):
        safe = validate_inputs(features, mask)
        expected = torch.tensor([bit == '1' for bit in self.code], device=mask.device)
        if not torch.equal(mask, expected.expand_as(mask)):
            raise ValueError('Combination-specific model received a different combination')
        embedding = torch.cat([self.projection[modality](safe[modality]) for modality in self.present], dim=-1)
        return self.head(embedding).reshape(len(mask))


class MedFuseStyle(nn.Module):
    """MedFuse fusion.py: packed single-layer LSTM, generalized from 2 to 3 tokens.

    Pinned author commit 3f8b54ec555ac9b8e84ebf98c4854aa6fbd0e4fa,
    models/fusion.py:109-153. h_n[-1] intentionally fixes batch=1 squeeze.
    """
    def __init__(self):
        super().__init__()
        self.projection = nn.ModuleDict({modality: nn.Linear(DIMS[modality], 128) for modality in MODALITIES})
        self.lstm_fusion_layer = nn.LSTM(128, 128, num_layers=1, batch_first=True, dropout=0.)
        self.head = nn.Linear(128, 1)

    def forward(self, features, mask):
        safe = validate_inputs(features, mask)
        tokens = torch.stack([self.projection[modality](safe[modality]) for modality in MODALITIES], dim=1)
        # Compact arbitrary missing positions, not just truncate a sequence with holes.
        compact = [tokens[row][mask[row]] for row in range(len(mask))]
        padded = pad_sequence(compact, batch_first=True)
        lengths = mask.sum(dim=1).to(device='cpu', dtype=torch.int64)
        packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm_fusion_layer(packed)
        return self.head(hidden[-1]).reshape(len(mask))


def shared_logit_pool(shared_features, mask):
    """logit(mean(sigmoid(h))) over available modalities; stable author pooling generalization."""
    if shared_features.ndim != 3 or mask.shape != shared_features.shape[:2] or not mask.any(1).all():
        raise ValueError('Shared pooling requires at least one available representation')
    valid = mask.unsqueeze(-1)
    positive = F.logsigmoid(shared_features).masked_fill(~valid, float('-inf'))
    negative = F.logsigmoid(-shared_features).masked_fill(~valid, float('-inf'))
    pooled = torch.logsumexp(positive, dim=1) - torch.logsumexp(negative, dim=1)
    if not torch.isfinite(pooled).all():
        raise ValueError('Nonfinite pooled shared representation')
    return pooled


def positive_event_sigmoid_jsd(first_logits, second_logits, valid):
    """Author positive-event sigmoid-JSD only; masked numerator fixed before reduction.

    DrFuse e399cc459cd26d12795f801a7e4ba4af81161745,
    models/drfuse_trainer.py:JSD.forward. NO complementary (1-p) term added.
    Author feature SUM is preserved, then mean over valid samples.
    """
    if first_logits.shape != second_logits.shape or first_logits.ndim != 2 or valid.shape != first_logits.shape[:1]:
        raise ValueError('Invalid shared-pair alignment shape')
    first, second = first_logits[valid], second_logits[valid]
    if len(first) == 0:
        return differentiable_zero(first_logits, second_logits)
    log_first, log_second = F.logsigmoid(first), F.logsigmoid(second)
    log_midpoint = torch.logaddexp(log_first, log_second) - math.log(2.)
    per_feature = .5 * (log_first.exp() * (log_first - log_midpoint)
                        + log_second.exp() * (log_second - log_midpoint))
    result = per_feature.sum(dim=-1).mean()
    if not torch.isfinite(result):
        raise ValueError('Nonfinite shared alignment')
    return result


class DrFuseStyle(nn.Module):
    """Three frozen-modality shared/distinct DrFuse-style model, not an exact reproduction.

    Pinned author models/drfuse.py: shared_project, logit pooling, attention q/v/k,
    auxiliary heads, and class-specific final head are retained/adapted.
    """
    def __init__(self):
        super().__init__()
        self.shared = nn.ModuleDict({modality: nn.Linear(DIMS[modality], 128) for modality in MODALITIES})
        self.distinct = nn.ModuleDict({modality: nn.Linear(DIMS[modality], 128) for modality in MODALITIES})
        self.shared_project = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 128),
                                            nn.ReLU(), nn.Linear(128, 128))
        self.distinct_heads = nn.ModuleDict({modality: nn.Linear(128, 1) for modality in MODALITIES})
        self.fuse_model_shared = nn.Linear(128, 1)
        self.attn_proj = nn.Linear(128, (2 + 1) * 128)
        self.final_pred_fc = nn.Linear(128, 1)

    def forward(self, features, mask, return_details=False):
        safe = validate_inputs(features, mask)
        shared = torch.stack([self.shared[modality](safe[modality]) for modality in MODALITIES], dim=1)
        shared = self.shared_project(shared)
        distinct = torch.stack([self.distinct[modality](safe[modality]) for modality in MODALITIES], dim=1)
        # No absent branch biases enter shared pooling, query averaging, or fused content.
        shared = torch.where(mask.unsqueeze(-1), shared, torch.zeros_like(shared))
        distinct = torch.where(mask.unsqueeze(-1), distinct, torch.zeros_like(distinct))
        pooled = shared_logit_pool(shared, mask)
        distinct_logits = torch.stack([self.distinct_heads[modality](distinct[:, index]).squeeze(-1)
                                       for index, modality in enumerate(MODALITIES)], dim=1)
        shared_logits = self.fuse_model_shared(pooled).squeeze(-1)
        attention_input = torch.cat([distinct, pooled.unsqueeze(1)], dim=1)
        representation_mask = torch.cat([mask, torch.ones(len(mask), 1, dtype=torch.bool, device=mask.device)], dim=1)
        # Exact author q, v, per-disease k order; one target means one key block.
        query, values, keys = self.attn_proj(attention_input).chunk(3, dim=-1)
        query_mean = (query * representation_mask.unsqueeze(-1)).sum(dim=1) / representation_mask.sum(dim=1, keepdim=True)
        attention_logits = torch.einsum('bd,bkd->bk', query_mean, keys) / math.sqrt(128)
        attention_logits = attention_logits.masked_fill(~representation_mask, float('-inf'))
        attention = F.softmax(attention_logits, dim=-1)
        final_feature = torch.einsum('bk,bkd->bd', attention, values)
        final_logits = self.final_pred_fc(final_feature).squeeze(-1)
        if not torch.isfinite(final_logits).all() or not torch.isfinite(attention).all():
            raise ValueError('Nonfinite DrFuse-style output')
        result = dict(logits=final_logits, final_logits=final_logits, distinct_logits=distinct_logits,
                    shared_logits=shared_logits, feat_shared=shared, feat_distinct=distinct,
                    feat_pooled_shared=pooled, feat_final=final_feature, attention_weights=attention,
                    attn_weights=attention.unsqueeze(1), representation_mask=representation_mask,
                    availability_mask=mask)
        return result if return_details else final_logits

    @staticmethod
    def loss_terms(outputs, labels, mask):
        return drfuse_loss(outputs, labels, mask)


def drfuse_loss(outputs, labels, mask):
    """Fixed coefficient-one author loss families with explicit 3-modality reductions.

    Return tensor dict: total/final_bce/distinct_bce/shared_bce/alignment/
    orthogonality/ranking; active-pair counts are diagnostic only.
    """
    logits = outputs['logits']
    if labels.shape != logits.shape or not torch.isfinite(labels).all() or not ((labels == 0) | (labels == 1)).all():
        raise ValueError('DrFuse loss needs aligned finite binary labels [B]')
    if not torch.equal(mask, outputs['availability_mask']):
        raise ValueError('Loss mask differs from forward mask')
    final_bce = F.binary_cross_entropy_with_logits(logits, labels, reduction='mean')
    shared_bce = F.binary_cross_entropy_with_logits(outputs['shared_logits'], labels, reduction='mean')
    raw_distinct = F.binary_cross_entropy_with_logits(outputs['distinct_logits'], labels[:, None].expand(-1, 3), reduction='none')
    # Each modality has coefficient one, matching the author's sum of auxiliary heads.
    distinct_bce = sum(masked_mean(raw_distinct[:, index], mask[:, index]) for index in range(3))
    orthogonality = sum(masked_mean(F.cosine_similarity(outputs['feat_shared'][:, index],
                            outputs['feat_distinct'][:, index], dim=-1, eps=1e-8).abs(), mask[:, index])
                        for index in range(3))
    alignment_pairs = []
    for first, second in itertools.combinations(range(3), 2):
        valid = mask[:, first] & mask[:, second]
        if valid.any():
            alignment_pairs.append(positive_event_sigmoid_jsd(outputs['feat_shared'][:, first],
                                      outputs['feat_shared'][:, second], valid))
    alignment = torch.stack(alignment_pairs).mean() if alignment_pairs else differentiable_zero(outputs['feat_shared'])
    # Ranking orientation from author trainer: smaller DETACHED auxiliary BCE -> larger weight.
    # Preserve tie direction: (loss_i < loss_j) maps to +1, otherwise -1; margin stays zero.
    auxiliary_logits = torch.cat([outputs['distinct_logits'], outputs['shared_logits'][:, None]], dim=1)
    auxiliary_bce = F.binary_cross_entropy_with_logits(auxiliary_logits.detach(), labels[:, None].expand(-1, 4), reduction='none')
    ranking_pairs = []
    paired_rows = mask.sum(dim=1) >= 2
    for first, second in itertools.combinations(range(4), 2):
        valid = paired_rows & outputs['representation_mask'][:, first] & outputs['representation_mask'][:, second]
        if valid.any():
            target = 2. * (auxiliary_bce[:, first] < auxiliary_bce[:, second]).to(logits.dtype) - 1.
            pair_loss = F.margin_ranking_loss(outputs['attention_weights'][:, first], outputs['attention_weights'][:, second],
                                             target, margin=0., reduction='none')
            valid_pair_loss = pair_loss[valid]
            ranking_pairs.append(valid_pair_loss.sum() / max(1e-6, valid_pair_loss[valid_pair_loss > 0].numel()))
    ranking = torch.stack(ranking_pairs).mean() if ranking_pairs else differentiable_zero(outputs['attention_weights'])
    total = final_bce + distinct_bce + shared_bce + alignment + orthogonality + ranking
    result = dict(total=total, final_bce=final_bce, distinct_bce=distinct_bce, shared_bce=shared_bce,
                  alignment=alignment, orthogonality=orthogonality, ranking=ranking,
                  active_alignment_pairs=logits.new_tensor(len(alignment_pairs)),
                  active_ranking_pairs=logits.new_tensor(len(ranking_pairs)))
    if not all(torch.isfinite(value).all() for value in result.values()):
        raise ValueError('Nonfinite DrFuse-style loss component')
    return result


class ZeroFillAdapter(nn.Module):
    """Inference adapter for an already-fit complete Fusion; no new parameters.

    Missing embeddings are zeroed AFTER the original projection. The original
    complete fuser sees all 3 slots, with no availability embedding or attention mask.
    """
    def __init__(self, formal_fusion):
        super().__init__()
        if formal_fusion.proposed or formal_fusion.family not in ('concat', 'weighted', 'transformer'):
            raise ValueError('Zero-fill wraps only a formal complete-input Fusion')
        self.formal_fusion = formal_fusion

    def forward(self, features, mask):
        safe = validate_inputs(features, mask)
        projected = {modality: torch.where(mask[:, index:index+1], self.formal_fusion.projection[modality](safe[modality]),
                                           torch.zeros(len(mask), self.formal_fusion.cfg['d'],
                                                       device=mask.device, dtype=safe[modality].dtype))
                     for index, modality in enumerate(MODALITIES)}
        if self.formal_fusion.family == 'transformer':
            tokens = torch.stack([projected[modality] for modality in MODALITIES], dim=1)
            return self.formal_fusion.forward_tokens(tokens, torch.ones_like(mask))
        if self.formal_fusion.family == 'weighted':
            weights = self.formal_fusion.fusion.attention(torch.cat([projected[modality] for modality in sorted(projected)], dim=-1))
            self.formal_fusion.last_weights = weights.detach()
        return self.formal_fusion.head(self.formal_fusion.fusion(projected)).reshape(len(mask))
