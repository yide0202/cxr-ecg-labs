"""Sequential U14 gates; never treat unfinished or blocked analysis as passed."""
from common import *
import argparse

def accept106():
    step_pass(105);verify_lock()
    audit=read(ROOT/'01_inventory/u14/audit_round01.json')
    check(audit['blocking_count']==0 and audit['overall_verdict'] in ['PASS','WARN'],'Independent audit blocking or incomplete')
    stats=read(ROOT/'07_analysis/statistics/statistics_manifest.json')
    cal=read(ROOT/'07_analysis/calibration/calibration_manifest.json')
    ci=read(ROOT/'07_analysis/calibration/calibration_ci_manifest.json')
    check(all(x['status']=='COMPLETE' for x in (stats,cal,ci)),'106 component unfinished')
    check(stats['settings']['bootstrap_replicates']==9999 and stats['primary_hypotheses']==214,'Statistics plan mismatch')
    check(stats['patient_clusters']==249 and stats['admissions']==251,'Statistics cohort mismatch')
    check(ci['rows']==708 and ci['test_fit'] is False,'Calibration CI invalid')
    paths=['07_analysis/statistics/statistics_manifest.json','07_analysis/calibration/calibration_manifest.json',
           '07_analysis/calibration/calibration_ci_manifest.json','01_inventory/u14/audit_round01.json',
           '07_analysis/calibration/calibration_metrics.csv','07_analysis/calibration/calibration_slopes.csv',
           '07_analysis/calibration/reliability_bins.csv','07_analysis/calibration/calibration_ci.csv']
    write_json('01_inventory/u14/step106_acceptance.json',{'status':'PASS','step':106,
       'bootstrap_replicates':9999,'paired_contrasts':107,'holm_hypotheses':214,
       'calibration_fit_split':'validation','test_slope_usage':'diagnostic only, never prediction correction',
       'raw_results_unchanged':True,'audit_independence':'same-family provisional','blocking_count':0,
       'evidence_sha256':{r:sha(ROOT/r) for r in paths},'final_lock_sha256':LOCK_SHA})
    print('STEP106_PASS',flush=True)

def accept107():
    step_pass(106);verify_lock()
    a=read(ROOT/'07_analysis/interpretability/acceptance.json')
    e=read(ROOT/'07_analysis/interpretability/efficiency_acceptance.json')
    check(a['status']==e['status']=='PASS','107 subtask unfinished')
    check(a['interpretation_records']==a['expected_records'],'Attribution coverage incomplete')
    check(e['rows']==84,'Efficiency coverage incomplete')
    f=pd.read_csv(ROOT/'07_analysis/efficiency.csv')
    check(np.isfinite(f['torch_supported_2x_MAC_FLOPs']).all() and f['torch_supported_2x_MAC_FLOPs'].gt(0).all(),'Operation estimates invalid')
    write_json('01_inventory/u14/step107_acceptance.json',{'status':'PASS','step':107,
       'interpretation_records':a['interpretation_records'],'efficiency_rows':84,'major_issues':0,
       'flop_scope':'Official supported matrix/attention operation estimate; not an exact all-operator FLOPs count',
       'evidence_sha256':{r:sha(ROOT/r) for r in ['07_analysis/interpretability/acceptance.json','07_analysis/interpretability/efficiency_acceptance.json','07_analysis/efficiency.csv']},
       'final_lock_sha256':LOCK_SHA})
    print('STEP107_PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',type=int,choices=[106,107]);a=p.parse_args()
    (accept106 if a.step==106 else accept107)()
