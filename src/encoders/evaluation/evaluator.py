"""U09/66 binary metrics using scikit-learn; no score rescaling or test tuning.

AUPRC means non-interpolated average_precision_score, as in MedFuse code.
Undefined metrics are JSON null with explicit reasons, not invented numbers.
Predictions are admission-level (one frozen sample per hospitalization).
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix, brier_score_loss
from src.training.trainer import move_batch


def binary_metrics(labels, probabilities, *, logits=None, threshold=.5):
    y=np.asarray(labels); p=np.asarray(probabilities,dtype=np.float64)
    if y.ndim!=1 or p.ndim!=1 or y.shape!=p.shape: raise ValueError('Metric shape mismatch')
    if not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Invalid label or probability')
    if not 0<=threshold<=1: raise ValueError('Invalid threshold')
    result={k:None for k in ['loss','AUROC','AUPRC','F1','Sensitivity','Specificity','Brier']}
    result.update(n=len(y),positives=int(y.sum()),threshold=threshold,undefined={})
    if not len(y):
        result['undefined']={k:'empty input' for k in ['loss','AUROC','AUPRC','F1','Sensitivity','Specificity','Brier']}
        result['prevalence']=None
        return result
    y=y.astype(np.int64); result['prevalence']=float(y.mean())
    if logits is not None:
        z=np.asarray(logits,dtype=np.float64)
        if z.shape!=y.shape or not np.isfinite(z).all(): raise ValueError('Invalid logits')
        expected=torch.sigmoid(torch.from_numpy(z)).numpy()
        if not np.allclose(expected,p,rtol=1e-7,atol=1e-9): raise ValueError('Logits/probabilities disagree')
        result['loss']=float(np.mean(np.logaddexp(0.,z)-y*z))
    else:
        # Numeric protection ONLY for log loss; all other metrics use original p.
        q=np.clip(p,np.finfo(np.float64).eps,1-np.finfo(np.float64).eps)
        result['loss']=float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q)))
    pred=(p>=threshold).astype(np.int64)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    result['confusion_matrix']={'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}
    result['F1']=float(f1_score(y,pred,zero_division=0))
    if not tp and not fp and not fn: result['undefined']['F1']='zero denominator; library convention 0'
    result['Sensitivity']=float(tp/(tp+fn)) if tp+fn else None
    result['Specificity']=float(tn/(tn+fp)) if tn+fp else None
    if not tp+fn: result['undefined']['Sensitivity']='no positive labels'
    if not tn+fp: result['undefined']['Specificity']='no negative labels'
    result['Brier']=float(brier_score_loss(y,p))
    if len(np.unique(y))==2: result['AUROC']=float(roc_auc_score(y,p))
    else: result['undefined']['AUROC']='single label class'
    if y.sum(): result['AUPRC']=float(average_precision_score(y,p))
    else: result['undefined']['AUPRC']='no positive labels'
    return result


@torch.inference_mode()
def evaluate(model,loader,device,amp=False,*,model_id='unspecified',seed=0,threshold=.5):
    model.eval(); records=[]; all_logits=[]
    for batch in loader:
        device_batch=move_batch(batch,device)
        with torch.autocast(device_type=torch.device(device).type,dtype=torch.float16,enabled=amp):
            z=model(device_batch).reshape(-1)
        z=z.detach().double().cpu()
        if not torch.isfinite(z).all(): raise FloatingPointError('Nonfinite evaluation logits')
        p=torch.sigmoid(z).numpy(); y=batch['label'].cpu().numpy().reshape(-1)
        if len(z)!=len(y): raise ValueError('Evaluation logit/label mismatch')
        if not np.isin(y,[0,1]).all(): raise ValueError('Nonbinary evaluation labels')
        all_logits.extend(z.tolist())
        for i in range(len(y)):
            records.append(dict(sample_id_hash=batch['sample_id_hash'][i],label=int(y[i]),
                probability=float(p[i]),modality_mask=''.join(str(int(v)) for v in batch['availability_mask'][i]),
                model_id=model_id,seed=seed,split=batch['split'][i]))
    frame=pd.DataFrame(records,columns=['sample_id_hash','label','probability','modality_mask','model_id','seed','split'])
    if len(frame)!=len(loader.dataset) or frame.sample_id_hash.duplicated().any():
        raise ValueError('Evaluation coverage or duplicate identity error')
    metrics=binary_metrics(frame.label.to_numpy(),frame.probability.to_numpy(),logits=all_logits,threshold=threshold)
    return metrics,frame
