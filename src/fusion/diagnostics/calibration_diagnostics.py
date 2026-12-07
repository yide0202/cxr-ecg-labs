"""Canonical metrics plus risk ECE and Weighted-reference RPD, without calibration."""
from common import *
def main():
    step_pass(104);f=pd.read_parquet(ROOT/'07_analysis/all_predictions.parquet');wide=[]
    old=pd.read_csv(ROOT/'07_analysis/unified_test_metrics.csv').set_index('task_id')
    check(old.index.is_unique,'Old task metrics not unique')
    max_delta=0.
    for task,g in f.groupby('task_id',sort=False):
        m=metric_values(g.label.to_numpy(),g.logit.to_numpy())
        for k in METRICS:
            if k=='ECE':continue
            delta=abs(float(old.loc[task,k])-float(m[k]));max_delta=max(max_delta,delta);check(delta<1e-12,'Original run metric changed '+task+' '+k)
        row={k:g[k].iloc[0] for k in ('model','model_id','seed','seed_label','protocol','suite','requested_combination','missing_rate')}
        row.update(task_id=task,combination=str(g.combination.iloc[0]) if g.combination.nunique()==1 else 'mixed_rate',**m);wide.append(row)
    w=pd.DataFrame(wide);ref=w[w.model.eq('weighted_fusion')].set_index('seed')
    check(sorted(ref.index.tolist())==SEEDS,'Weighted reference incomplete')
    for metric in ('AUPRC','AUROC'):
        denom=w.seed.map(ref[metric]);check((denom>0).all(),'RPD reference denominator zero')
        w['RPD_'+metric]=(denom-w[metric])/denom
    rows=[]
    for row in w.to_dict('records'):
        metadata={k:row[k] for k in ('task_id','model','model_id','seed','seed_label','protocol','suite','requested_combination','missing_rate','combination','n','positive','prevalence')}
        for k in METRICS+['RPD_AUPRC','RPD_AUROC']:
            value=float(row[k]);check(np.isfinite(value),'Nonfinite metric')
            if k not in ('loss','RPD_AUPRC','RPD_AUROC'):check(0<=value<=1,'Metric outside [0,1]')
            rows.append(dict(**metadata,metric=k,value=value,threshold=.5,calibration='uncalibrated',ece_bins=15,ece_definition='equal_width_probability_risk',rpd_reference='weighted_fusion_111_same_seed' if k.startswith('RPD') else None))
    p=save_csv('07_analysis/all_metrics_long.csv',pd.DataFrame(rows))
    save_csv('07_analysis/statistics/metrics_wide.csv',w)
    write_json('01_inventory/u14/step105_acceptance.json',dict(status='PASS',step=105,tasks=len(w),metric_rows=len(rows),metric_count=10,original_metric_max_abs_error=max_delta,all_ranges_valid=True,rpd_formula='(Weighted111_same_seed - current)/Weighted111_same_seed',rpd_negative_values_retained=True,rpd_metrics=['AUPRC','AUROC'],ece_bins=15,ece_definition='sum_bin |sum(p-y)| / N; equal-width risk bins [0,1]',output_sha256=sha(p),final_lock_sha256=LOCK_SHA))
    print('STEP105_PASS',len(rows),'metric rows',flush=True)
if __name__=='__main__':main()
