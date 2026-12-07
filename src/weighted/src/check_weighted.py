"""P1-06 audited original Weighted Fusion inference; no training or repair."""
from pathlib import Path
import sys,os,json,hashlib,datetime,traceback
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1]
for env in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR']:
 p=R/'runtime'/env.lower();p.mkdir(parents=True,exist_ok=True);os.environ[env]=str(p)
import numpy as np,pandas as pd,torch
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
from threadpoolctl import threadpool_limits
from audited_runtime import CompleteModel,ZeroFillAdapter,MODALITIES,validate_inputs
from source_encoder_exact import SourceEncoder
CODES=('001','010','100','011','101','110','111');SEEDS=tuple(range(20260904,20260909))
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,v):
 path=R/path;path.parent.mkdir(exist_ok=True,parents=True)
 with path.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def state_hash(model):
 h=hashlib.sha256()
 for n,t in model.state_dict().items():h.update(n.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def mask(code,n):return torch.tensor([[b=='1' for b in code]],dtype=torch.bool).expand(n,-1)
def slicing(features,s):return {m:t[s] for m,t in features.items()}
def manual(fusion,feat,m):
 safe=validate_inputs(feat,m)
 z={mod:torch.where(m[:,i:i+1],fusion.projection[mod](safe[mod]),torch.zeros(len(m),128)) for i,mod in enumerate(MODALITIES)}
 zstack=torch.stack([z[mod] for mod in MODALITIES],dim=1)
 w=fusion.fusion.attention(torch.cat([z[mod] for mod in sorted(z)],-1))
 q=torch.stack([fusion.fusion.encoding_projection[mod](z[mod]) for mod in sorted(z)],dim=1)
 weighted=w[:,:,None]*q;v=weighted.sum(1);logit=fusion.head(v).flatten()
 bias=torch.stack([fusion.fusion.encoding_projection[mod].bias for mod in sorted(z)],dim=0)
 return dict(projected=zstack,weights=w,internal_projected=q,weighted=weighted,fused=v,logit=logit,second_projection_bias=bias)
def infer(model,features,code,wrapped=True):
 zs=[];ws=[]
 adapter=ZeroFillAdapter(model.fusion).eval().requires_grad_(False)
 for start in range(0,len(features['cxr']),16):
  feat=slicing(features,slice(start,start+16));m=mask(code,len(feat['cxr']))
  z=adapter(feat,m) if wrapped else model(feat,m)
  zs.append(z.numpy());ws.append(model.fusion.last_weights.numpy())
 return np.concatenate(zs),np.concatenate(ws)
def main():
 assert not (R/'results/COMPLETE.json').exists()
 plan=read(R/'configs/DIAGNOSTIC_PLAN.json');add=read(R/'configs/RAW_INPUT_TEST_ADDENDUM.json')
 code_lock=read(R/'configs/CODE_LOCK.json')
 for rel,h in code_lock['files'].items():assert sha(R/rel)==h,rel
 for rel,h in plan['files'].items():assert sha(R/rel)==h,rel
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 cohort=pd.read_parquet(R/'inputs/cohort.parquet');assert len(cohort)==3503 and cohort.subject_id.nunique()==3295 and cohort.hadm_id.is_unique
 y=cohort.hospital_expire_flag.to_numpy(dtype=np.int64);assert y.sum()==207
 bindings=read(R/'configs/CHECKPOINT_BINDINGS.json');lock=read(R/'inputs/MODEL_LOCK.json')
 testrows=[];statrows=[];patientrows=[];weightrows=[];statechecks=[];rawrows=[];rawsamples=[];formulafacts=[]
 for binding in bindings:
  seed=binding['seed'];cp=R/binding['checkpoint'];assert sha(cp)==binding['checkpoint_sha256']
  cfg=binding['config'];torch.manual_seed(seed);model=CompleteModel(cfg).eval().requires_grad_(False)
  st=torch.load(cp,map_location='cpu',weights_only=False);assert st['config']==cfg;model.load_state_dict(st['model'],strict=True);before=state_hash(model)
  features={m:torch.from_numpy(np.load(R/f'inputs/features/{seed}/{m}.npy',allow_pickle=False)) for m in MODALITIES}
  with np.load(R/f'inputs/predictions/{seed}/zerofill_weighted/logits.npz') as z:old={c:np.array(z['combination_'+c]) for c in CODES}
  with np.load(R/f'inputs/predictions/{seed}/weighted_fusion/logits.npz') as z:oldfull=np.array(z['combination_111'])
  assert np.array_equal(old['111'],oldfull),'Original adapter complete prediction differs from full source'
  allfull,_=infer(model,features,'111',wrapped=False)
  adapter=ZeroFillAdapter(model.fusion).eval().requires_grad_(False)
  formulafacts.append(dict(seed=seed,parameters=sum(p.numel() for p in model.parameters()),first_projection_bias={m:float(model.fusion.projection[m].bias.abs().max()) for m in MODALITIES},second_projection_bias={m:float(model.fusion.fusion.encoding_projection[m].bias.abs().max()) for m in MODALITIES},gate_bias_absmax=float(model.fusion.fusion.attention[0].bias.abs().max()),head_bias=float(model.fusion.head.bias.item())))
  for code in CODES:
   fresh,weights=infer(model,features,code);historic_p=expit(old[code].astype('float64'));fresh_p=expit(fresh.astype('float64'))
   le=float(np.max(np.abs(fresh-old[code])));pe=float(np.max(np.abs(fresh_p-historic_p)))
   testrows.append(dict(seed=seed,combination=code,test='historical_prediction_reproduction',cases=3503,max_logit_error=le,max_probability_error=pe,logit_atol=1e-4,probability_atol=1e-5,bitwise_equal=bool(np.array_equal(fresh,old[code])),passed=bool(le<=1e-4 and pe<=1e-5),note='CPU FP32 rerun versus original CUDA FP32 logits; bitwise and tolerance checks reported separately'))
   if code=='111':
    testrows.append(dict(seed=seed,combination=code,test='adapter_complete_equals_original_complete_path',cases=3503,max_logit_error=float(np.abs(fresh-allfull).max()),max_probability_error=float(np.abs(expit(fresh.astype(float))-expit(allfull.astype(float))).max()),logit_atol=0.,probability_atol=0.,bitwise_equal=bool(np.array_equal(fresh,allfull)),passed=bool(np.array_equal(fresh,allfull))))
   small=slicing(features,slice(0,64));m=mask(code,64);base=adapter(small,m)
   if code!='111':
    gen=torch.Generator().manual_seed(seed+1024)
    for mode in ['finite_random','nan','inf']:
     changed={k:v.clone() for k,v in small.items()}
     for j,mod in enumerate(MODALITIES):
      if code[j]=='0':changed[mod]=torch.randn(changed[mod].shape,generator=gen)*1000 if mode=='finite_random' else torch.full_like(changed[mod],float(mode))
     output=adapter(changed,m);err=float((output-base).abs().max())
     testrows.append(dict(seed=seed,combination=code,test='masked_source_feature_'+mode,cases=64,max_logit_error=err,max_probability_error=float((output.sigmoid()-base.sigmoid()).abs().max()),logit_atol=0.,probability_atol=0.,bitwise_equal=bool(torch.equal(output,base)),passed=bool(torch.equal(output,base))))
   detail=manual(model.fusion,slicing(features,slice(0,16)),mask(code,16));actual=adapter(slicing(features,slice(0,16)),mask(code,16));err=float((actual-detail['logit']).abs().max());sumerr=float(np.abs(weights.sum(-1)-1).max())
   testrows.append(dict(seed=seed,combination=code,test='manual_formula_and_all_slot_softmax',cases=16,max_logit_error=err,logit_atol=1e-5,weight_sum_max_error=sumerr,weight_sum_atol=1e-6,passed=bool(err<=1e-5 and sumerr<=1e-6)))
   if code.count('1')==1:
    absent=torch.tensor([v=='0' for v in code]);equalbias=torch.equal(detail['internal_projected'][:,absent],detail['second_projection_bias'][absent].unsqueeze(0).expand(16,-1,-1));zero=bool(torch.count_nonzero(detail['projected'][:,absent])==0)
    testrows.append(dict(seed=seed,combination=code,test='single_modal_intermediate_formula',cases=16,absent_first_projection_exact_zero=zero,absent_second_projection_exact_bias=equalbias,available_weight_mean=float(weights[:,np.array(list(code))=='1'].sum(1).mean()),all_weight_sum_max_error=sumerr,available_weight_expected_one=False,passed=bool(zero and equalbias and sumerr<=1e-6)))
   idir=R/'results/intermediates';idir.mkdir(exist_ok=True);np.savez_compressed(idir/f'{seed}_{code}_first16.npz',**{k:v.detach().numpy() for k,v in detail.items()},mask=mask(code,16).numpy(),hadm_id=cohort.hadm_id.to_numpy()[:16])
   sel=np.array([v=='1' for v in code]);wr=dict(seed=seed,combination=code,available_weight_mean=float(weights[:,sel].sum(1).mean()),missing_weight_mean=float(weights[:,~sel].sum(1).mean()),all_weight_sum_max_error=sumerr)
   for i,mname in enumerate(MODALITIES):wr['weight_'+mname+'_mean']=float(weights[:,i].mean());wr['weight_'+mname+'_min']=float(weights[:,i].min());wr['weight_'+mname+'_max']=float(weights[:,i].max())
   weightrows.append(wr)
   p=historic_p;row=dict(seed=seed,combination=code,n=len(y),prevalence=float(y.mean()),mean_probability=float(p.mean()),sd_probability=float(p.std(ddof=1)),AUPRC=float(average_precision_score(y,p)),AUROC=float(roc_auc_score(y,p)),Brier=float(brier_score_loss(y,p)),brier_negative_conditional=float((p[y==0]**2).mean()),brier_positive_conditional=float(((1-p[y==1])**2).mean()),brier_negative_contribution=float(np.mean((p-y)**2*(y==0))),brier_positive_contribution=float(np.mean((p-y)**2*(y==1))))
   for q in plan['quantiles']:row['q'+str(q)]=float(np.quantile(p,q))
   for t in [.01,.05]:row['probability_below_'+str(t)]=float(np.mean(p<t))
   for t in [.95,.99]:row['probability_above_'+str(t)]=float(np.mean(p>t))
   statrows.append(row)
   f=cohort[['subject_id','hadm_id','sample_id_hash']].copy();f['label']=y;f['seed']=seed;f['combination']=code;f['logit_original']=old[code];f['probability_original']=p;f['logit_cpu_recomputed']=fresh;f['probability_cpu_recomputed']=fresh_p;f['checkpoint_sha256']=binding['checkpoint_sha256']
   for i,mname in enumerate(MODALITIES):f['available_'+mname]=bool(sel[i]);f['weight_'+mname+'_cpu']=weights[:,i]
   patientrows.append(f)
  # Actual model-input tensor perturbation, two fixed admissions, every seed/modality.
  for j,mod in enumerate(MODALITIES):
   source=lock['sources'][str(seed)][mod];enc=SourceEncoder(source,mod).eval().requires_grad_(False);edigest=enc.scoped_digest()
   x=torch.from_numpy(np.load(R/f'inputs/raw_{mod}_first2.npy'));changed=torch.full_like(x,.123)
   original_feature=enc(x);changed_feature=enc(changed);featuredelta=float((original_feature-changed_feature).abs().max());assert featuredelta>0,'Degenerate raw perturbation did not alter encoder feature'
   assert enc.scoped_digest()==edigest
   for code in CODES:
    if code[j]!='0':continue
    a=slicing(features,slice(0,2));b={k:v.clone() for k,v in a.items()};a[mod]=original_feature;b[mod]=changed_feature
    first=adapter(a,mask(code,2));second=adapter(b,mask(code,2));err=float((first-second).abs().max())
    rawrows.append(dict(seed=seed,modality=mod,combination=code,cases=2,input_shape=list(x.shape[1:]),raw_tensor_max_change=float((x-changed).abs().max()),encoded_feature_max_change=featuredelta,max_logit_error=err,max_probability_error=float((first.sigmoid()-second.sigmoid()).abs().max()),atol=0.,passed=bool(torch.equal(first,second)),source_state_unchanged=enc.scoped_digest()==edigest,source_checkpoint_sha256=source['checkpoint_sha256']))
   rawsamples.append(dict(seed=seed,modality=mod,source_state_before=edigest,source_state_after=enc.scoped_digest(),source_checkpoint_sha256=source['checkpoint_sha256'],new_encoder_batches=2))
   del enc
  after=state_hash(model);assert before==after
  statechecks.append(dict(seed=seed,before=before,after=after,checkpoint_sha256=sha(cp),unchanged=before==after));print('SEED_COMPLETE',seed,flush=True)
 d=pd.DataFrame(statrows);d.to_csv(R/'results/probability_metrics_each_seed.csv',index=False,encoding='utf-8-sig');pd.DataFrame(testrows).to_csv(R/'results/deterministic_tests.csv',index=False,encoding='utf-8-sig');pd.DataFrame(rawrows).to_csv(R/'results/raw_tensor_tests.csv',index=False,encoding='utf-8-sig');pd.DataFrame(weightrows).to_csv(R/'results/weights_each_seed.csv',index=False,encoding='utf-8-sig');pd.concat(patientrows,ignore_index=True).to_parquet(R/'results/weighted_diagnostic_predictions.parquet',index=False)
 cols=[c for c in d.columns if c not in ['seed','combination']];s=d.groupby('combination')[cols].mean().reset_index();s.to_csv(R/'results/probability_metrics_mean5.csv',index=False,encoding='utf-8-sig')
 metrics=['AUPRC','AUROC','Brier'];summaries=[]
 ref=pd.read_csv(R/'inputs/metrics_mean_and_patient_ci.csv');perref=pd.read_csv(R/'inputs/metrics_each_seed.csv');maxerr=0.
 for _,row in d.iterrows():
  target=perref[(perref.method=='zerofill_weighted')&(perref.seed==row.seed)&(perref.condition=='combination_'+row.combination)];assert len(target)==1
  for metric in metrics:maxerr=max(maxerr,abs(row[metric]-target.iloc[0][metric]))
 for view,codes in [('complete',['111']),('macro6_missing',list(CODES[:-1])),('macro7',list(CODES))]:
  arr=d[d.combination.isin(codes)].groupby('seed')[metrics].mean()
  for metric in metrics:
   original=ref[(ref.method=='zerofill_weighted')&(ref.condition==('combination_111' if view=='complete' else view))&(ref.metric==metric)].iloc[0]
   value=float(arr[metric].mean());diff=abs(value-original.mean_5_seeds);maxerr=max(maxerr,diff)
   summaries.append(dict(view=view,metric=metric,mean_5_seeds=value,sample_sd=float(arr[metric].std(ddof=1)),source_mean=float(original.mean_5_seeds),source_ci_low=float(original.ci_low),source_ci_high=float(original.ci_high),error=diff,aggregation='per3503 metric by combination and seed, average combinations equally within seed then average5 seeds'))
 pd.DataFrame(summaries).to_csv(R/'results/aggregation_reproduction.csv',index=False,encoding='utf-8-sig');assert maxerr<1e-10
 brier=s[s.combination!='111'][['combination','Brier']].sort_values('Brier',ascending=False).copy();brier['contribution_to_macro6']=brier.Brier/6;brier['share_of_sum6']=brier.Brier/brier.Brier.sum();brier.to_csv(R/'results/brier_drivers.csv',index=False,encoding='utf-8-sig')
 write('results/source_and_state_tests.json',dict(model_states=statechecks,raw_encoder_states=rawsamples,formula_facts=formulafacts))
 failed=[r for r in testrows+rawrows if not r['passed']]
 complete=dict(status='COMPLETE' if not failed else 'COMPLETED_WITH_TEST_FAILURES',models=5,admissions=3503,patients=3295,combination_model_metrics=35,prediction_rows=3503*35,new_training_runs=0,new_raw_source_encoder_forward_batches=30,raw_tensor_test_groups=len(rawrows),deterministic_test_groups=len(testrows),failed_tests=failed,source_metrics_max_error=maxerr,code_sha256=sha(Path(__file__)),plan_sha256=sha(R/'configs/DIAGNOSTIC_PLAN.json'),code_lock_sha256=sha(R/'configs/CODE_LOCK.json'),raw_addendum_sha256=sha(R/'configs/RAW_INPUT_TEST_ADDENDUM.json'),max_historical_probability_error=max(r.get('max_probability_error',0) for r in testrows if r['test']=='historical_prediction_reproduction'),max_historical_logit_error=max(r.get('max_logit_error',0) for r in testrows if r['test']=='historical_prediction_reproduction'),all_source_model_states_unchanged=True)
 write('results/COMPLETE.json',complete);print(json.dumps(complete,ensure_ascii=False),flush=True)
if __name__=='__main__':
 try:
  with threadpool_limits(limits=1),torch.inference_mode():main()
 except Exception as e:
  write('results/FAILED.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
