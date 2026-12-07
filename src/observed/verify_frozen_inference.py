from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd,torch
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
import model_bridge as b
R=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for v in iter(lambda:f.read(8*1024*1024),b''):h.update(v)
 return h.hexdigest()
def main():
 out=R/'inventory/FROZEN_INFERENCE_INDEPENDENT_ACCEPTANCE.json';assert not out.exists()
 receipt=json.loads((R/'predictions/INFERENCE_COMPLETE.json').read_text());assert receipt['status']=='COMPLETE'
 c=pd.read_parquet(R/'data/cohort_expanded.parquet');c=c.sort_values('row_id').reset_index(drop=True);c['mask']=c['mask'].astype(str).str.zfill(3)
 expected=c[c.eligible_inference].copy();assert len(expected)==81779
 assert set(c[c.role.eq('evaluation')].subject_id).isdisjoint(c[c.role.eq('reserved_calibration')].subject_id)
 rows=[];checks=[]
 for seed in b.SEEDS:
  path=R/'predictions'/f'{seed}_actual.parquet';assert sha(path)==receipt['files'][path.name]
  p=pd.read_parquet(path);p['mask']=p['mask'].astype(str).str.zfill(3)
  for key in ['row_id','subject_id','hadm_id','sample_id_hash','role','label','mask']:
   assert np.array_equal(p[key],expected[key]),(seed,key)
  assert p.seed.eq(seed).all() and p.hadm_id.is_unique
  assert np.array_equal(expit(p.logit.to_numpy(float)),p.probability.to_numpy())
  ev=p[p.role.eq('evaluation')]
  for code in ['all_nonempty','001','010','100','011','101','110','111']:
   g=ev if code=='all_nonempty' else ev[ev['mask'].eq(code)]
   defined=len(g)>0 and g.label.nunique()==2
   rows.append(dict(seed=seed,mask=code,admissions=len(g),patients=g.subject_id.nunique(),deaths=int(g.label.sum()),AUPRC=float(average_precision_score(g.label,g.probability)) if defined else None,AUROC=float(roc_auc_score(g.label,g.probability)) if defined else None,Brier=float(brier_score_loss(g.label,g.probability)) if len(g) else None))
  model,binding=b.load_fusion('our',seed);before=b.frozen_digest(model)
  arrays={m:np.load(R/'features'/str(seed)/(m+'.npy'),mmap_mode='r') for m in b.MODALITIES}
  mask=np.load(R/'data/availability_mask.npy');errors=[];perturb=[];replayed=0
  with torch.inference_mode():
   for code in ['001','010','100','011','101','110']:
    g=p[p['mask'].eq(code)].head(16);ix=g.row_id.to_numpy(int)
    feats={m:torch.from_numpy(np.array(a[ix],copy=True)).cuda() for m,a in arrays.items()};mk=torch.from_numpy(mask[ix]).cuda()
    z=model(feats,mk);error=float(np.max(abs(z.cpu().numpy().astype(float)-g.logit.to_numpy(float))))
    assert error<=1e-6,('checkpoint_replay',seed,code,error)
    bad={m:torch.where(mk[:,j:j+1],feats[m],torch.full_like(feats[m],float('nan'))) for j,m in enumerate(b.MODALITIES)}
    z2=model(bad,mk);assert torch.equal(z,z2),(seed,code,'missing_content_influence')
    errors.append(error);perturb.append(0.);replayed+=len(g)
  assert before==b.frozen_digest(model)
  checks.append(dict(seed=seed,replayed=replayed,masks=6,max_logit_error=max(errors),allowed_logit_error=1e-6,masked_nan_perturbation_max_error=max(perturb),parameters_and_buffers_unchanged=True))
  del model,arrays;torch.cuda.empty_cache()
 pd.DataFrame(rows).to_csv(R/'statistics/independent_sklearn_point_metrics.csv',index=False,encoding='utf-8-sig')
 result=dict(status='PASS',inference_receipt_sha256=sha(R/'predictions/INFERENCE_COMPLETE.json'),code_sha256=sha(__file__),five_seeds_complete=True,role_and_patient_alignment=True,evaluation_only_metrics=True,internal251_read=False,new_model_fits=0,checks=checks)
 out.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(result),flush=True)
if __name__=='__main__':main()