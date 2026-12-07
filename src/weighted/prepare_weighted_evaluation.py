from pathlib import Path
import model_bridge as b
from weighted_w2_common import BASE,save_json
from infer import PLAN,SUP
code=[b.ROOT/'code'/name for name in ('infer_s05_weighted.py','statistics_s05_weighted.py','model_bridge.py','baseline_loaders.py','s05_w2_common.py','frozen_statistics.py')]
code += [b.MAIN/'mainline_retrain_v2/src/u14/statistics.py']
for p in code:compile(p.read_text(encoding='utf-8-sig'),str(p),'exec')
identities=[SUP/'DATA_LOCK.json',SUP/'MODEL_LOCK.json',b.ROOT/'s05/preparation/CURRENT_BASELINE_IDENTITIES.json']
for seed in b.SEEDS:
 for m in b.MODALITIES:identities.append(SUP/f'features/{seed}/{m}_manifest.json')
 for m in ('zerofill_weighted','proposed','proposed_no_consistency'):identities.append(SUP/f'predictions/{seed}/{m}/manifest.json')
plan={'status':'LOCKED_BEFORE_W2_TRAINING_AND_EVALUATION','cohort':'unchanged original supplementary3503/3295/207','no_internal251':True,'new_inference_methods':['w1','w2'],'reuse_original':['w0','proposed','proposed_no_consistency'],'masks':list(b.COMBINATIONS),'seeds':list(b.SEEDS),'batch_size':16,'precision':'FP32','no_calibration':True,'no_fit_using_evaluation_data':True,'patient_bootstrap_replicates':2000,'patient_bootstrap_seed':20260908,'original_shared_patient_draws_must_match_exactly':True,'metrics':['AUPRC','AUROC','Brier','F1','Sensitivity','Specificity','ECE','loss'],'aggregation':'perseed metrics then mean/sampleSD; macro6 and macro7 equal metric weights','contrasts':['w1 minus w0','w2 minus w1','proposed minus w2','proposed_no_consistency minus w2'],'no_CXR_diagnostic_masks':['001','010','011'],'prediction_distribution_quantiles':[0,.01,.05,.25,.5,.75,.95,.99,1],'extreme_probability_thresholds':[.01,.99],'risk_bins':15,'four_checks':['W1full=W0','maskedcontentinvariance','singleweight1','availableweightsum1'],'full_saved_probability_atol':1e-6,'full_saved_logit_atol':1e-5,'masked_content_logit_atol':0.,'no_new_Holm_tests':True,'required_gates':['s07/S07_COMPLETE.json','s05/W2_ALL5_FROZEN.json'],'code_files':[{'path':str(p),'sha256':b.sha(p)} for p in code],'source_identity_files':[{'path':str(p),'sha256':b.sha(p)} for p in identities]}
save_json(PLAN,plan,exclusive=True);PLAN.with_suffix('.sha256').write_text(b.sha(PLAN)+'  '+PLAN.name+'\n',encoding='ascii')
print('S05_EVALUATION_LOCKED_NO_EVALUATION_READ')