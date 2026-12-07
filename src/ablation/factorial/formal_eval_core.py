"""Verbatim pure functions from registered U14 and frozen inference.
No import of source modules and no automatic filesystem/data access.
All actual supplementary reads must be gated by this experiment's final model lock.
"""
import numpy as np
import torch
from scipy.special import expit
from torch.utils.data import DataLoader
MODALITIES=('cxr','ecg','labs')
COMBINATIONS=('001','010','100','011','101','110','111')
METRICS=('AUROC','AUPRC','F1','Sensitivity','Specificity','Brier','ECE','loss')
def check(ok,message):
    if not ok: raise RuntimeError(message)


def require(condition, message):
    if not condition:
        raise ValueError(message)

def _ratio(a, b, zero=0.):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)),
                                     zero, dtype=np.float64), where=np.asarray(b) != 0)

def weighted_metrics(labels, probability, weights, *, logits=None, ece_bins=15):
    """Eight metrics for each count/weight row; output float64[B,8].

Both classes need positive weight. Tied scores are grouped before AP/ROC
integration; zero-weight score groups contribute zero. ECE uses 15 risk bins
[k/15,(k+1)/15), final bin closed at 1. Original logits provide exact stable BCE.
"""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probability, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 1:
        w = w[None, :]
    require(y.ndim == 1 and p.shape == y.shape and w.ndim == 2
            and w.shape[1] == len(y) and len(y) > 0, 'Metric shape mismatch')
    require(np.isin(y, [0, 1]).all() and np.isfinite(p).all()
            and ((p >= 0) & (p <= 1)).all(), 'Invalid label/probability')
    require(np.isfinite(w).all() and (w >= 0).all(), 'Invalid bootstrap weights')
    require(ece_bins == 15, 'The prespecified ECE uses exactly 15 risk bins')
    total = w.sum(axis=1)
    positive = w @ y
    negative = total - positive
    require((positive > 0).all() and (negative > 0).all(), 'Single-class metric draw')
    order = np.argsort(-p, kind='stable')
    score = p[order]
    last = np.r_[np.flatnonzero(np.diff(score)), len(y) - 1]
    sorted_w = w[:, order]
    tp_curve = np.cumsum(sorted_w * y[order], axis=1)[:, last]
    fp_curve = np.cumsum(sorted_w * (1 - y[order]), axis=1)[:, last]
    group_positive = np.diff(tp_curve, axis=1, prepend=0.)
    group_negative = np.diff(fp_curve, axis=1, prepend=0.)
    ap = np.sum(_ratio(tp_curve, tp_curve + fp_curve) * group_positive, axis=1) / positive
    auc = np.sum(group_negative * (tp_curve - group_positive / 2), axis=1) / (positive * negative)
    pred = p >= .5
    tp = w @ (y * pred)
    fp = w @ ((1 - y) * pred)
    fn = positive - tp
    tn = negative - fp
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    sensitivity = tp / positive
    specificity = tn / negative
    brier = (w @ ((p - y) ** 2)) / total
    bin_index = np.minimum((p * ece_bins).astype(np.int64), ece_bins - 1)
    residual = (p - y)[:, None] * (bin_index[:, None] == np.arange(ece_bins))
    ece = np.abs(w @ residual).sum(axis=1) / total
    if logits is None:
        require(((p > 0) & (p < 1)).all(), 'Endpoint probabilities require original logits')
        z = np.log(p) - np.log1p(-p)
    else:
        z = np.asarray(logits, dtype=np.float64)
        require(z.shape == y.shape and np.isfinite(z).all(), 'Invalid logits')
        require(np.allclose(expit(z), p, rtol=0, atol=2e-14), 'Logit/probability mismatch')
    loss = (w @ (np.logaddexp(0, z) - y * z)) / total
    answer = np.column_stack((auc, ap, f1, sensitivity, specificity, brier, ece, loss))
    require(np.isfinite(answer).all(), 'Nonfinite metric')
    require((answer[:, :7] >= -2e-14).all() and (answer[:, :7] <= 1 + 2e-14).all(),
            'Metric range invalid')
    return answer

def patient_cluster_counts(labels, patient_ids, replicates=2000, seed=20260908):
    """Unstratified patient draws retaining all admissions in each cluster.

Single-class draws are rejected jointly for all models; rejection count and
the accepted shared matrix are preserved. No sampling seeds are selected.
"""
    y = np.asarray(labels, dtype=np.int64)
    patient_ids = np.asarray(patient_ids)
    require(y.shape == patient_ids.shape and y.ndim == 1, 'Cluster identity shape mismatch')
    require(np.isin(y, [0, 1]).all() and np.unique(y).size == 2, 'Cluster labels invalid')
    patients, inverse = np.unique(patient_ids, return_inverse=True)
    require(len(patients) > 1 and replicates >= 2, 'Insufficient clusters/replicates')
    rng = np.random.default_rng(seed)
    rows = np.empty((replicates, len(patients)), dtype=np.int32)
    rejected = 0
    accepted = 0
    cluster_positive = np.bincount(inverse, weights=y, minlength=len(patients))
    cluster_negative = np.bincount(inverse, weights=1-y, minlength=len(patients))
    while accepted < replicates:
        selected = rng.integers(0, len(patients), size=len(patients))
        count = np.bincount(selected, minlength=len(patients))
        if count @ cluster_positive <= 0 or count @ cluster_negative <= 0:
            rejected += 1
            require(rejected <= replicates*10, 'Excessive single-class bootstrap draws')
            continue
        rows[accepted] = count
        accepted += 1
    return patients, inverse, rows, rows[:, inverse], rejected

def centered_bootstrap_pvalue(point_difference, bootstrap_differences):
    """Approximate nonstudentized two-sided H0: population difference is zero.

Null proxy = delta_star - delta_hat, NOT delta_star. Monte Carlo correction
is (extreme+1)/(B+1). CIs remain prespecified percentile intervals.
"""
    draws = np.asarray(bootstrap_differences, dtype=np.float64)
    require(draws.ndim == 1 and len(draws) >= 2 and np.isfinite(draws).all()
            and np.isfinite(point_difference), 'Invalid bootstrap test data')
    centered = draws - float(point_difference)
    tolerance = 100*np.finfo(np.float64).eps*max(1., abs(float(point_difference)))
    extreme = np.count_nonzero(np.abs(centered) >= abs(float(point_difference))-tolerance)
    return float((extreme+1)/(len(draws)+1))

def holm_adjust(pvalues):
    """Statsmodels' sorted step-down Bonferroni formula, no new dependency."""
    p = np.asarray(pvalues, dtype=np.float64)
    require(p.ndim == 1 and len(p)>0 and np.isfinite(p).all()
            and ((p>=0)&(p<=1)).all(), 'Invalid Holm family')
    order = np.argsort(p, kind='stable')
    adjusted_sorted = np.minimum(1., np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    result = np.empty_like(p)
    result[order] = adjusted_sorted
    return result

def _infer(model, dataset, code_masks):
    """Only frozen input features enter the model, never labels or sample identifiers."""
    logs = {code: np.full(len(dataset), np.nan, dtype=np.float32) for code in code_masks}
    seen = []
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0, drop_last=False):
            rows = batch['row'].numpy()
            seen.extend(rows.tolist())
            features = {modality: batch[modality].cuda(non_blocking=False) for modality in MODALITIES}
            for code, mask in code_masks.items():
                availability = torch.from_numpy(np.array(mask[rows], copy=True)).cuda()
                logits = model(features, availability)
                check(logits.shape == (len(rows),) and not logits.requires_grad and torch.isfinite(logits).all().item(),
                      'Malformed, nonfinite, or gradient-enabled test output')
                logs[code][rows] = logits.cpu().numpy()
    check(seen == list(range(len(dataset))), 'Test inference omitted, duplicated, or reordered rows')
    check(all(np.isfinite(value).all() for value in logs.values()), 'Incomplete/nonfinite test predictions')
    return logs

def select_rate_logits(logs, codes):
    """Pure selection from seven existing per-patient predictions; no random sampling."""
    check(set(logs) == set(COMBINATIONS), 'Rate selection requires all seven combinations')
    codes = np.asarray(codes).astype(str)
    check(codes.ndim == 1 and set(codes).issubset(COMBINATIONS), 'Invalid rate combination vector')
    matrix = np.stack([logs[code] for code in COMBINATIONS], axis=1)
    check(matrix.shape == (len(codes), 7) and np.isfinite(matrix).all(), 'Seven-combination prediction shape/finite mismatch')
    column = np.asarray([COMBINATIONS.index(code) for code in codes], dtype=np.int64)
    return matrix[np.arange(len(codes)), column]
