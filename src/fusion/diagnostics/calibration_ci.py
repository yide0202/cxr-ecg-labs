"""Patient-paired calibration evidence, conditional on validation-fit temperatures."""
from common import *
from scipy.special import expit
from importlib.util import spec_from_file_location,module_from_spec
def run():
    step_pass(105)
    receipt=read(ROOT/'07_analysis/calibration/calibration_manifest.json');check(receipt['status']=='COMPLETE','Calibration incomplete')
    weights_path=ROOT/'07_analysis/statistics/bootstrap_patient_weights.npz';check(weights_path.exists(),'Statistics must finish before calibration CI')
    bootstrap=np.load(weights_path,allow_pickle=False);ids=bootstrap['sample_id_hash'].astype(str);w=bootstrap['admission_counts'].astype(float)
    check(w.shape==(9999,len(ids)),'Unexpected amended bootstrap count')
    w=np.vstack([np.ones((1,len(ids))),w]);n=w.sum(1)
    f=pd.read_parquet(ROOT/'07_analysis/calibration/calibrated_predictions.parquet')
    points={};draws={};rows=[]
    for key,g in f.groupby(['model','suite','requested_combination','missing_rate'],dropna=False,sort=False):
        key=(str(key[0]),str(key[1]),'' if pd.isna(key[2]) else str(key[2]),'' if pd.isna(key[3]) else str(key[3]));values=[]
        for seed in SEEDS:
            q=g[g.seed.eq(seed)].set_index('sample_id_hash').loc[ids];y=q.label.to_numpy(float)
            per_version=[]
            for col in ('uncalibrated_probability','probability'):
                p=q[col].to_numpy();bins=np.minimum((p*15).astype(int),14)
                brier=(w@((p-y)**2))/n;residual=(p-y)[:,None]*(bins[:,None]==np.arange(15))
                ece_value=np.abs(w@residual).sum(1)/n
                per_version.append(np.column_stack([brier,ece_value]))
            values.append(np.stack(per_version,axis=1))
        # [draw including original, seed, version, metric]
        v=np.stack(values,axis=1);points[key]=v[0];draws[key]=v[1:]
    for method in MISSING_METHODS:
        for view,codes in [('macro7',COMBINATIONS),('missing6',COMBINATIONS[:-1])]:
            key=(method,view,'','');parts=[(method,'7comb',c,'') for c in codes]
            points[key]=np.mean([points[x] for x in parts],axis=0);draws[key]=np.mean([draws[x] for x in parts],axis=0)
    for key,point in points.items():
        summary=point.mean(0);boot=draws[key].mean(1)
        for j,metric in enumerate(('Brier','ECE')):
            for version,k in [('uncalibrated',0),('validation_temperature',1),('calibrated_minus_uncalibrated',None)]:
                if k is None:v=summary[1,j]-summary[0,j];b=boot[:,1,j]-boot[:,0,j];sd=(point[:,1,j]-point[:,0,j]).std(ddof=1)
                else:v=summary[k,j];b=boot[:,k,j];sd=point[:,k,j].std(ddof=1)
                low,high=np.quantile(b,[.025,.975]);rows.append(dict(model=key[0],suite=key[1],requested_combination=key[2],missing_rate=key[3],metric=metric,calibration=version,mean=float(v),sample_sd=float(sd),ci95_low=float(low),ci95_high=float(high),bootstrap_replicates=9999,bootstrap_seed=20260908,seeds=5,scope='patient-cluster conditional on fixed five models and validation-fit temperatures; uncertainty in temperature fitting not resampled'))
    save_csv('07_analysis/calibration/calibration_ci.csv',pd.DataFrame(rows))
    write_json('07_analysis/calibration/calibration_ci_manifest.json',dict(status='COMPLETE',rows=len(rows),task_groups=len(points),patient_weights_sha256=sha(weights_path),temperature_lock_sha256=sha(ROOT/'07_analysis/calibration/temperature_fit_lock.json'),refitted_temperatures_in_bootstrap=False,conditioned_on_validation_calibrators=True,test_fit=False))
    print('CALIBRATION_CI_COMPLETE',len(rows),flush=True)
if __name__=='__main__':run()
