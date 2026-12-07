"""Preclinical synthetic tests and immutable newS07 implementation lock."""
from expanded_calibration_common import *
import importlib
from scipy.special import expit
def main():
 rng=np.random.default_rng(1707);mod=importlib.import_module('evaluate_expanded_calibration')
 y=np.array([0,1]*40,dtype=float);z=rng.normal(size=len(y));w=rng.integers(0,4,size=(7,len(y))).astype(float);w[:,0:2]=1
 maximum=0.
 for zz in [z,z+.7,-.4+1.6*z,np.stack([z+.1*k for k in range(len(w))])]:
  batch=mod.basic_batch(y,zz,w)
  for j,ww in enumerate(w):
   line=zz if zz.ndim==1 else zz[j];p=point_metrics(y,line,ww,diagnostics=False)
   diff=abs(batch[j]-p);finite=np.isfinite(diff)
   maximum=max(maximum,float(diff[finite].max()))
 require(maximum<1e-12,'Vectorizedevaluation mismatch')
 g=fit_glm(y,z,kind='offset');h=fit_glm(y,z+.7,kind='offset')
 require(g['valid'] and h['valid'] and abs(h['alpha']-(g['alpha']-.7))<1e-8,'Offsetaffineidentity')
 a=fit_glm(y,z,kind='two');b=fit_glm(y,-.4+1.6*z,kind='two')
 require(a['valid'] and b['valid'] and abs(b['beta']-a['beta']/1.6)<1e-8,'Slopeaffineidentity')
 for yy,zz in [(np.zeros(10),np.arange(10)),(np.array([]),np.array([]))]:
  for kind in ['offset','two']:require(not fit_glm(yy,zz,kind=kind,positive=kind=='two')['valid'],'Missingclassnotrejected')
 test=np.ones((5,7,3,10));test[2,3,2,0]=np.nan
 require(np.isnan(strictmean(strictmean(test,1),0)[2,0]),'Incomplete macro silentlyaveraged')
 vv=np.ones((5,7,2),bool);vv[3,2,1]=False;common=vv.all((0,2));require(not common[2] and common.sum()==6,'Commonmaskpopulation')
 codefiles=['expanded_s07_common.py','fit_expanded_s07.py','evaluate_expanded_calibration.py','lock_expanded_s07.py','expanded_statistics.py']
 for f in codefiles:compile((R/'code'/f).read_text(encoding='utf8'),str(R/'code'/f),'exec')
 plan=dict(status='LOCKED_PRE_FIT_PRE_EVALUATION',code_hashes={f:sha(R/'code'/f) for f in codefiles},original_glm_source=str(SOURCE),original_glm_source_sha256=sha(SOURCE),protocol_sha256=sha(R/'config/EXPANSION_PROTOCOL_LOCK.json'),fit_library='statsmodels Binomial GLM, original frozen s07 fit_glm AST',point_cells=35,methods=['Araw','Binterceptoffset','Cintercept+slope'],planned_point_fit_calls=70,bootstrap_replicates=2000,bootstrap_fit_count='2000 per validpoint;invalidpoint remainsNE and not rescued',calibration_bootstrap_seed=2026120107,evaluation_bootstrap='reuse S02 evaluationpatient counts,mapping and seed20260904',workers=4,source_views='onlyactualmask percase;no artificial unavailableviews',method_failures='singleclass/perfectseparation/nonconvergence/nonfinite/Cbeta<=0 -> NE;no fallback',full_cohort='all rawA retained;B/CfullmetricsNE if any presentmask invalid for correspondingseed',common_subset='intersection of masks where B/C valid for all5seeds;based exclusively on calibrationfits;coverage reported',macro='strictmean of fixed six/sevencomponents;NaNpropagates;no availablemaskaverage calledMacro7',diagnostic_eval_glm='used only for calibration intercept/slope measurement,never parametersappliedto predictions',mixedmask_ranking='may change due mask-specific transformations;invariance tested onlywithinmask',original4183503_unchanged=True,internal251_access=False,newmodel_fits=0,synthetic_tests={'status':'PASS','clinical_data_read':False,'basic_batch_max_error':maximum,'offset_and_slope_affine_identities':True,'empty_singleclass_failures':True,'strictmacro':True,'commonmask':True})
 dump(R/'inventory/EXPANDED_S07_IMPLEMENTATION_LOCK.json',plan);print(json.dumps(plan['synthetic_tests']),flush=True)
if __name__=='__main__':main()
