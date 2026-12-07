"""Read-only localization of saved two-source bootstrap ranking saturation; no refits or result replacement."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from scipy.special import expit
R=Path(__file__).resolve().parents[1];E=R/'s07/evaluation';C=R/'s07/calibration';I=R/'inventory'
a=np.load(E/'all_bootstrap_metrics.npz');cal=np.load(C/'all_parameters.npz');ev=np.load(E/'evaluation_input.npz')
codes=['001','010','100','011','101','110','111']; rows=[]; counts=[];maxfixed=0.;maxB=0.;maxpoint=0.
common=a['two_source_common_estimable_subset']; common5valid=np.isfinite(common[:,2,:,[7,8]]).all(axis=(0,2)) if False else np.isfinite(common[:,2,:,:][:,:,[7,8]]).all(axis=(0,2))
for j,mask in enumerate(codes):
 for m in [1,2]:
  d=a['point_'+mask][:,m,[7,8]]-a['point_'+mask][:,0,[7,8]]
  if np.isfinite(d).any():maxpoint=max(maxpoint,float(np.nanmax(abs(d))))
  d=a['fixed_'+mask][:,m,:,:][:,:,[7,8]]-a['fixed_'+mask][:,0,:,:][:,:,[7,8]]
  if np.isfinite(d).any():maxfixed=max(maxfixed,float(np.nanmax(abs(d))))
 v=a['two_source_'+mask];db=v[:,1,:,:][:,:,[7,8]]-v[:,0,:,:][:,:,[7,8]]
 if np.isfinite(db).any():maxB=max(maxB,float(np.nanmax(abs(db))))
 d=v[:,2,:,:][:,:,[7,8]]-v[:,0,:,:][:,:,[7,8]];bad=np.isfinite(d)&(abs(d)>1e-12)
 counts.append(dict(mask=mask,changed_metric_cells=int(bad.sum()),changed_seed_draws=int(bad.any(-1).sum())))
 for i,draw in np.argwhere(bad.any(-1)):
  alpha,beta=cal['bootstrap'][draw,i,j,1];z=ev['logit'][i,ev['mask']==mask];zc=alpha+beta*z;p=expit(zc)
  rows.append(dict(mask=mask,seed=int(20260904+i),draw=int(draw),alpha=float(alpha),beta=float(beta),calibration_valid=bool(cal['bootstrap_valid'][draw,i,j,1]),n=len(z),unique_raw_logit=len(np.unique(z)),unique_cal_logit=len(np.unique(zc)),unique_cal_probability=len(np.unique(p)),probability_zero=int((p==0).sum()),probability_one=int((p==1).sum()),cal_logit_min=float(zc.min()),cal_logit_max=float(zc.max()),AUROC_difference=float(d[i,draw,0]),AUPRC_difference=float(d[i,draw,1]),common_C_ranking_finite=bool(np.isfinite(common[i,2,draw,7:9]).all()),common_five_seed_draw_ranking_finite=bool(common5valid[draw])))
f=pd.DataFrame(rows);f.to_csv(I/'S07_RANK_SATURATION_AFFECTED_DRAWS.csv',index=False)
out=dict(status='NUMERICAL_RANKING_FAILURE_LOCATED',point_withinmask_max_error=maxpoint,fixed_parameters_bootstrap_withinmask_max_error=maxfixed,two_source_B_withinmask_max_error=maxB,two_source_C_counts=counts,affected_seed_mask_draws=len(f),possible_common_C_seed_draws=int(f.loc[f.common_C_ranking_finite,['seed','draw']].drop_duplicates().shape[0]),possible_common_five_seed_C_draws=int(f.loc[f.common_five_seed_draw_ranking_finite,'draw'].nunique()),max_AUROC_absolute_difference=float(f.AUROC_difference.abs().max()),max_AUPRC_absolute_difference=float(f.AUPRC_difference.abs().max()),cause='Finite positive-slope C bootstrap fits can yield extreme logits, and float64 expit creates new exact probability ties at zero/one. Ranking evaluated on probabilities therefore loses strict monotonicity numerically.',unchanged=['data','model weights','calibration point and bootstrap parameters','stored logits','stored probabilities','Brier','NLL','CITL/slope diagnostics'],possible_affected_outputs=['two-source C per-mask AUROC/AUPRC','two-source C mixed common-subset AUROC/AUPRC','derived two-source ranking CIs and paired ranking CIs'],no_new_fits=True,no_statistics_replaced=True,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(I/'S07_RANK_SATURATION_DIAGNOSTIC.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(out,ensure_ascii=False,indent=2))
