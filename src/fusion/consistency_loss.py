"""Locked Topic96 probability-MSE consistency using official torch.nn.functional."""
import torch
from torch.nn import functional as F


def consistency_loss(logits, teacher_probability, mask, kind='mse'):
    if kind != 'mse':
        raise ValueError('Formal final fit permits probability MSE only; no new loss search')
    if logits.ndim != 1 or teacher_probability.shape != logits.shape:
        raise ValueError('Teacher/student probability shapes differ')
    if mask.dtype != torch.bool or mask.shape != (len(logits), 3) or not mask.any(1).all():
        raise ValueError('Consistency requires a nonempty three-modality boolean mask')
    teacher = teacher_probability.detach()
    if not torch.isfinite(logits).all() or not torch.isfinite(teacher).all():
        raise ValueError('Nonfinite teacher/student output')
    if not ((teacher >= 0) & (teacher <= 1)).all():
        raise ValueError('Teacher output is not a probability')
    partial = ~mask.all(1)
    if not partial.any():
        return logits.sum() * 0
    return F.mse_loss(logits[partial].sigmoid(), teacher[partial], reduction='mean')
