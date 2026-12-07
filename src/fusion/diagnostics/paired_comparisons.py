"""Standardize only final-lock-bound predictions, with exact patient/mask pairing."""
from common import *
from scipy.special import expit
def main():
    lock=verify_lock()
    from final_test_evaluation import load_evaluation_index
    bundles=load_evaluation_index(LOCK_SHA)
    if isinstance(bundles,dict):bundles=bundles['bundles']
    cohort=pd.read_parquet(ROOT/'03_processed/test/cohort.parquet')
    check(cohort.sample_id_hash.is_unique and cohort.split.eq('test').all(),'Invalid cohort identity')
    index=cohort.set_index('sample_id_hash');ids=index.index.tolist();parts=[];sources={};pairs={};task_count=0
    for b in bundles:
        p=ROOT/b['predictions'];sources[b['predictions']]=sha(p);f=pd.read_parquet(p)
        check(f.model_id.eq(b['method']).all() and f.seed.eq(b['seed']).all(),'Bundle model/seed mismatch')
        check(f.final_lock_sha256.eq(LOCK_SHA).all() and f.split.eq('test').all(),'Nonformal test binding')
        check(np.isfinite(f[['logit','probability']].to_numpy()).all() and f.probability.between(0,1).all(),'Nonfinite/out-of-range probability')
        check(np.allclose(expit(f.logit.to_numpy(float)),f.probability.to_numpy(),atol=1e-12,rtol=1e-12),'Logit/probability mismatch')
        check(f.combination.isin(COMBINATIONS).all() and f.modality_mask.eq(f.combination).all(),'Invalid modality mask')
        for task,g in f.groupby('task_id',sort=False):
            task_count+=1
            check(g.sample_id_hash.is_unique and set(g.sample_id_hash)==set(ids),'Task patient identity differs')
            g=g.set_index('sample_id_hash').loc[ids]
            for a,c in [('label','hospital_expire_flag'),('subject_id','subject_id'),('hadm_id','hadm_id')]:check(np.array_equal(g[a].to_numpy(),index[c].to_numpy()),'Sample/label/subject/hadm mismatch')
            key=(str(g.suite.iloc[0]),str(g.requested_combination.iloc[0]),str(g.missing_rate.iloc[0]))
            signature=tuple(g.modality_mask.tolist())
            if key[0] in ('7comb','missing_rate'):
                if key in pairs:check(pairs[key]==signature,'Methods/seeds use different patient masks')
                else:pairs[key]=signature
        f['model']=f['model_id'];f['mask']=f['modality_mask']
        for j,name in enumerate(('cxr','ecg','labs')):f['available_'+name]=f['mask'].str[j].eq('1')
        parts.append(f)
    allf=pd.concat(parts,ignore_index=True)
    check(len(bundles)==70 and task_count==510 and len(allf)==510*len(cohort),'Incomplete frozen task coverage')
    check(set(allf.model)==set(METHODS) and sorted(allf.seed.unique())==SEEDS,'Model/seed population changed')
    check(not allf.duplicated(['model','seed','task_id','sample_id_hash']).any(),'Duplicate prediction keys')
    p=target('07_analysis/all_predictions.parquet');check(not p.exists(),'Refusing prediction overwrite');allf.to_parquet(p,index=False)
    write_json('01_inventory/u14/step104_acceptance.json',dict(status='PASS',step=104,bundles=len(bundles),tasks=task_count,rows=len(allf),admissions=len(cohort),patients=int(cohort.subject_id.nunique()),mask_patterns=len(pairs),same_patient_and_mask_pairing=True,label_mismatches=0,duplicate_rows=0,final_lock_sha256=LOCK_SHA,output_sha256=sha(p),source_prediction_hashes=sources,source_cohort_sha256=sha(ROOT/'03_processed/test/cohort.parquet'),test_designation='historically exposed internal test'))
    print('STEP104_PASS',len(allf),'rows',task_count,'tasks',flush=True)
if __name__=='__main__':main()
