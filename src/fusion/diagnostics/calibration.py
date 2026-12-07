"""Step106 validation-only temperature fitting; additive test diagnostics.

Temperature recipe: gpleiss/temperature_scaling (author code, temperature_scaling.py).
Adaptation: binary cached logits and positive log-temperature, scipy bounded optimizer;
no neural weights or test-label-derived correction is fitted. Risk ECE differs from
the author's top-class-confidence ECE and is explicitly declared in u14_plan.json.
"""
from common import *
from scipy.special import expit
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
import torch,gc

DEST='07_analysis/calibration'
def _validation_frame(z,cohort,method,seed,code):
    f=cohort[['sample_id_hash','subject_id','hadm_id','hospital_expire_flag','split']].rename(columns={'hospital_expire_flag':'label'}).copy()
    f['logit']=np.asarray(z,float);f['probability']=expit(f.logit.to_numpy());f['model']=method;f['seed']=seed;f['mask']=code
    check(np.isfinite(f[['logit','probability']].to_numpy()).all(),'Invalid validation logit')
    return f

def prepare_validation():
    receipt=ROOT/DEST/'validation_manifest.json'
    if receipt.exists():
        r=read(receipt);check(sha(ROOT/DEST/'validation_predictions.parquet')==r['sha256'],'Derived validation changed')
        return pd.read_parquet(ROOT/DEST/'validation_predictions.parquet')
    lock=verify_lock();cohort=pd.read_parquet(ROOT/'03_processed/validation/cohort.parquet')
    check(cohort.split.eq('validation').all() and cohort.sample_id_hash.is_unique,'Invalid validation cohort')
    ids=cohort.sample_id_hash.tolist();gt=cohort.set_index('sample_id_hash');frames=[];inputs={}
    for run in lock['runs']:
        cfg=run['config'];path=ROOT/cfg['run_relpath']/'predictions.parquet';inputs[path.relative_to(ROOT).as_posix()]=sha(path)
        f=pd.read_parquet(path);check(f.split.eq('validation').all() and f.seed.eq(cfg['seed']).all(),'Training prediction identity differs')
        method='combination_specific' if cfg['family']=='combination_specific' else cfg['candidate_id']
        for code,g in f.groupby('modality_mask',sort=False):
            check(g.sample_id_hash.is_unique and set(g.sample_id_hash)==set(ids),'Validation sample mismatch')
            g=g.set_index('sample_id_hash').loc[ids];check(np.array_equal(g.label.to_numpy(),gt.loc[ids].hospital_expire_flag.to_numpy()),'Validation label mismatch')
            frames.append(_validation_frame(g.logit.to_numpy(),cohort,method,cfg['seed'],code))
    from encoders import SourceEncoder,sources_for
    from trainer import make_model,state_digest
    from experiment_spec import configs
    from baselines_models import ZeroFillAdapter
    for i,seed in enumerate(SEEDS,1):
        label=f'seed{i:02}';arrays={}
        for modality,role,code in [('cxr','C2','100'),('ecg','E0','010'),('labs','Labs','001')]:
            fp=ROOT/f'03_processed/features/{label}/{role}/validation.npy';inputs[fp.relative_to(ROOT).as_posix()]=sha(fp)
            arrays[modality]=np.load(fp,mmap_mode='r');check(len(arrays[modality])==len(cohort),'Validation feature count')
            model=SourceEncoder(sources_for('C2',seed)[modality],modality);before=state_digest(model)
            with torch.no_grad():z=model.output_head(torch.tensor(np.asarray(arrays[modality]).copy())).flatten().numpy()
            check(state_digest(model)==before,'Source changed during validation forward')
            frames.append(_validation_frame(z,cohort,role,seed,code));del model
        for cfg in [c for c in configs() if c['seed']==seed and c['stage']==10]:
            cp=ROOT/cfg['run_relpath']/'best.ckpt';state=torch.load(cp,map_location='cpu',weights_only=False)
            check(state['config']==cfg,'Validation model config mismatch')
            model=make_model(cfg);model.load_state_dict(state['model'],strict=True);model.requires_grad_(False);model.eval();before=state_digest(model)
            adapter=ZeroFillAdapter(model.fusion).eval();method={'complete_concat':'zerofill_concat','weighted_fusion':'zerofill_weighted','complete_transformer':'zerofill_transformer'}[cfg['candidate_id']]
            for code in COMBINATIONS:
                z=[]
                with torch.no_grad():
                    for start in range(0,len(cohort),16):
                        batch={m:torch.tensor(np.asarray(a[start:start+16]).copy(),device='cuda') for m,a in arrays.items()}
                        mask=torch.tensor([[c=='1' for c in code]],dtype=torch.bool,device='cuda').expand(len(batch['cxr']),-1)
                        z.append(adapter(batch,mask).cpu().numpy())
                z=np.concatenate(z);frames.append(_validation_frame(z,cohort,method,seed,code))
                if code=='111':
                    expected=next(f for f in frames if f.model.iloc[0]==cfg['candidate_id'] and f.seed.iloc[0]==seed and f['mask'].iloc[0]=='111')
                    check(np.allclose(z,expected.logit.to_numpy(),atol=5e-6,rtol=1e-6),'Zero-fill111 differs from full validation output')
            check(state_digest(model)==before,'Model state changed during validation forward')
            del adapter,model,state;gc.collect();torch.cuda.empty_cache()
        print('VALIDATION_FORWARD_COMPLETE',label,flush=True)
    result=pd.concat(frames,ignore_index=True)
    check(not result.duplicated(['model','seed','mask','sample_id_hash']).any(),'Duplicate validation rows')
    check(len(result)==310*len(cohort) and set(result.model)==set(METHODS),'Incomplete validation coverage')
    p=target(DEST+'/validation_predictions.parquet');check(not p.exists(),'Refusing validation overwrite');result.to_parquet(p,index=False)
    write_json(DEST+'/validation_manifest.json',dict(status='COMPLETE',rows=len(result),groups=310,sha256=sha(p),source_hashes=inputs,source_cohort_sha256=sha(ROOT/'03_processed/validation/cohort.parquet'),test_used=False,neural_parameter_updates=0,added_source_and_zerofill_validation_only=True))
    return result

def fit_temperature(frame):
    check(frame.split.eq('validation').all(),'Temperature fitting rejected non-validation data')
    y=frame.label.to_numpy(float);z=frame.logit.to_numpy(float)
    check(len(np.unique(y))==2 and np.isfinite(z).all(),'Invalid validation calibration population')
    def nll(logt):
        scaled=z/np.exp(logt);return float(np.mean(np.logaddexp(0,scaled)-y*scaled))
    fit=minimize_scalar(nll,bounds=(-6,6),method='bounded',options={'xatol':1e-10,'maxiter':1000})
    check(fit.success and np.isfinite(fit.x),'Temperature optimizer failure')
    check(fit.fun<=nll(0)+1e-8,'Temperature NLL worse than T1')
    return dict(temperature=float(np.exp(fit.x)),log_temperature=float(fit.x),validation_NLL_before=nll(0),validation_NLL_after=float(fit.fun),boundary=abs(fit.x)>5.999,fit_rows=len(y),optimizer_evaluations=int(fit.nfev))

def fit_all_temperatures(validation):
    rows=[]
    for (model,seed),f in validation.groupby(['model','seed'],sort=True):
        groups=f.groupby('mask') if model=='combination_specific' else [('shared',f)]
        for group,g in groups:rows.append(dict(model=model,seed=int(seed),calibrator_group=group,fit_split='validation',**fit_temperature(g)))
    check(len(rows)==100,'Expected 100 fixed temperature scalars')
    p=save_csv(DEST+'/temperatures.csv',pd.DataFrame(rows))
    write_json(DEST+'/temperature_fit_lock.json',dict(status='FROZEN_BEFORE_CALIBRATED_TEST_APPLICATION',temperatures_sha256=sha(p),validation_predictions_sha256=sha(ROOT/DEST/'validation_predictions.parquet'),plan_sha256=sha(ROOT/'05_configs/u14_plan.json'),test_labels_in_fit=False,scalars=100,neural_weights_updated=False,original_predictions_changed=False))
    return pd.DataFrame(rows)

def slope_diagnostic(y,z,subjects):
    """Unpenalized logistic diagnostic; its coefficients NEVER correct predictions."""
    estimator=LogisticRegression(penalty=None,solver='lbfgs',tol=1e-10,max_iter=2000)
    estimator.fit(np.asarray(z).reshape(-1,1),y)
    beta=np.r_[estimator.intercept_,estimator.coef_.ravel()];x=np.column_stack([np.ones(len(z)),z]);p=expit(x@beta)
    h=x.T@((p*(1-p))[:,None]*x);u=(y-p)[:,None]*x
    clusters=np.unique(subjects);scores=np.stack([u[subjects==s].sum(0) for s in clusters]);bread=np.linalg.pinv(h)
    v=bread@(scores.T@scores)@bread
    if len(clusters)>1:v*=len(clusters)/(len(clusters)-1)
    se=np.sqrt(np.maximum(np.diag(v),0))
    return dict(calibration_intercept=float(beta[0]),calibration_slope=float(beta[1]),slope_ci95_low=float(beta[1]-1.95996398454*se[1]),slope_ci95_high=float(beta[1]+1.95996398454*se[1]),slope_ci_method='patient-cluster sandwich Wald; diagnostic only',slope_fitted_on_evaluation_labels=True,slope_applied_as_correction=False,converged=bool(estimator.n_iter_[0]<2000),slope_unstable=bool(np.linalg.cond(h)>1e12))

def main():
    step_pass(105);validation=prepare_validation();temperatures=fit_all_temperatures(validation)
    tempmap={(r.model,int(r.seed),r.calibrator_group):r.temperature for r in temperatures.itertuples()}
    frozen=read(ROOT/DEST/'temperature_fit_lock.json');check(sha(ROOT/DEST/'temperatures.csv')==frozen['temperatures_sha256'],'Temperature changed before test application')
    # Test is opened in this phase only after the validation temperature lock exists.
    original=pd.read_parquet(ROOT/'07_analysis/all_predictions.parquet');original_sha=sha(ROOT/'07_analysis/all_predictions.parquet')
    out=original.copy();out['temperature']=[tempmap[(r.model,int(r.seed),r.mask if r.model=='combination_specific' else 'shared')] for r in out.itertuples()]
    out['uncalibrated_logit']=out.logit;out['uncalibrated_probability']=out.probability;out['logit']=out.logit/out.temperature;out['probability']=expit(out.logit.to_numpy());out['calibration']='validation_temperature'
    check(np.isfinite(out[['probability','logit','temperature']].to_numpy()).all(),'Nonfinite calibrated predictions')
    check(np.array_equal(out.probability.ge(.5),original.probability.ge(.5)),'Temperature scaling changed fixed0.5 decisions')
    p=target(DEST+'/calibrated_predictions.parquet');check(not p.exists(),'Refusing calibrated overwrite');out.to_parquet(p,index=False)
    measures=[];slopes=[];reliability=[]
    for task,g in out.groupby('task_id',sort=False):
        meta={k:g[k].iloc[0] for k in ('model','seed','protocol','suite','requested_combination','missing_rate')};meta['task_id']=task
        for label,z in [('uncalibrated',g.uncalibrated_logit.to_numpy()),('validation_temperature',g.logit.to_numpy())]:
            m=metric_values(g.label.to_numpy(),z);measures.append(dict(**meta,calibration=label,**m))
            slopes.append(dict(**meta,calibration=label,**slope_diagnostic(g.label.to_numpy(),z,g.subject_id.to_numpy())))
            probability=expit(z);b=np.minimum((probability*15).astype(int),14)
            for i in range(15):
                ix=b==i;reliability.append(dict(**meta,calibration=label,bin=i,bin_lower=i/15,bin_upper=(i+1)/15,n=int(ix.sum()),mean_probability=float(probability[ix].mean()) if ix.any() else None,observed_rate=float(g.label.to_numpy()[ix].mean()) if ix.any() else None))
    save_csv(DEST+'/calibration_metrics.csv',pd.DataFrame(measures));save_csv(DEST+'/calibration_slopes.csv',pd.DataFrame(slopes));save_csv(DEST+'/reliability_bins.csv',pd.DataFrame(reliability))
    check(sha(ROOT/'07_analysis/all_predictions.parquet')==original_sha,'Original test predictions changed')
    write_json(DEST+'/calibration_manifest.json',dict(status='COMPLETE',temperatures=100,temperature_boundary_count=int(temperatures.boundary.sum()),tasks=510,rows=len(out),original_predictions_sha256=original_sha,calibrated_predictions_sha256=sha(p),temperature_lock_sha256=sha(ROOT/DEST/'temperature_fit_lock.json'),test_used_to_fit_temperature=False,slope_is_evaluation_diagnostic_not_predictive_fit=True,all_fixed_threshold_predictions_unchanged=True,neural_training=False,original_full_reference_unchanged=True,test_designation='historically exposed internal test'))
    print('CALIBRATION_COMPLETE',len(out),'rows',flush=True)
if __name__=='__main__':main()
