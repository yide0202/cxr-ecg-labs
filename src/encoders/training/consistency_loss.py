"""Step 96: stopped full-reference teacher -> partial-view student.

Direct official torch.nn.functional.mse_loss on Bernoulli probabilities.
Teacher targets are supervision only; hospital_expire_flag remains the GT.
"""
import torch
import torch.nn.functional as F
from src.models.masked_inputs import check_availability

def consistency_loss(student_logits,teacher_probability,availability_mask,*,kind='probability_mse'):
    if kind!='probability_mse': raise ValueError('Only pre-registered probability MSE is enabled')
    if student_logits.ndim!=1 or teacher_probability.shape!=student_logits.shape:
        raise ValueError('Teacher/student shape mismatch')
    check_availability(availability_mask,(len(student_logits),3))
    if not bool(torch.isfinite(student_logits).all() and torch.isfinite(teacher_probability).all()):
        raise ValueError('Nonfinite student/teacher')
    if not bool(((teacher_probability>=0)&(teacher_probability<=1)).all()): raise ValueError('Invalid teacher probability')
    partial=~availability_mask.all(dim=1)
    if not bool(partial.any()): return student_logits.sum()*0.
    target=teacher_probability.detach()
    return F.mse_loss(student_logits[partial].sigmoid(),target[partial],reduction='mean')
