"""Raw validation metrics; no test entry point, threshold search, or calibration."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,confusion_matrix,brier_score_loss
from runtime import check

def metrics(labels,logits):
    y=np.asarray(labels,dtype=np.float64);z=np.asarray(logits,dtype=np.float64)
    check(y.ndim==1 and z.shape==y.shape and len(y)>0,'Metric dimension mismatch')
    check(np.isin(y,[0,1]).all() and np.isfinite(z).all(),'Invalid ground truth or nonfinite logits')
    p=expit(z);pred=p>=.5
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    both=len(np.unique(y))==2
    return dict(loss=float(np.mean(np.logaddexp(0,z)-y*z)),
        AUPRC=float(average_precision_score(y,p)) if y.sum()>0 else 0.,
        AUROC=float(roc_auc_score(y,p)) if both else None,
        Brier=float(brier_score_loss(y,p)),F1=float(f1_score(y,pred,zero_division=0)),
        Sensitivity=float(tp/(tp+fn)) if tp+fn else None,
        Specificity=float(tn/(tn+fp)) if tn+fp else None,
        TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),threshold=.5,n=len(y),positive=int(y.sum()),
        prevalence=float(y.mean()),mean_probability=float(p.mean()))
