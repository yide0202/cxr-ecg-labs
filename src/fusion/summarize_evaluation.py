"""Descriptive report inputs from the completed fixed suite; never fit or choose models."""
from runtime import *
import argparse
import numpy as np
import pandas as pd


def main(expected_sha):
    from final_lock import require_final_lock
    lock=require_final_lock(expected_sha)
    check(read(ROOT/'07_analysis/final_statistics_status.json')['status']=='COMPLETE','Final statistics not complete')
    target='07_analysis/final_report_data.json'
    check(not output(target).exists(),'Do not overwrite a completed report data record')
    rows=[];run_rows=[]
    for entry in lock['runs']:
        cfg=entry['config'];folder=output(cfg['run_relpath'])
        m=read(folder/'metrics.json');manifest=read(folder/'run_manifest.json');history=read(folder/'history.json')
        check(manifest['status']=='COMPLETE' and manifest['all_gradient_checks_passed'] is True
              and manifest['best_replay_passed'] is True,'Report run failed an acceptance check')
        best=history[int(m['best_epoch'])-1];last=history[-1]
        terminal_sign=bool(last['train_loss']<best['train_loss']
            and last['selection']['loss']>best['selection']['loss']
            and last['selection']['AUPRC']<best['selection']['AUPRC'])
        run_rows.append(dict(run_id=cfg['run_id'],family=cfg['candidate_id'],stage=cfg['stage'],seed=cfg['seed'],
            best_epoch=m['best_epoch'],epochs=m['epochs'],seconds=m['seconds'],
            fusion_parameters=m.get('trainable_parameters',m['total_parameters']),
            total_parameters=m['total_parameters'],terminal_overfitting_sign=terminal_sign,
            best_validation_AUPRC=m['selection']['AUPRC'],best_validation_Brier=m['selection']['Brier'],
            best_train_loss=best['train_loss'],last_train_loss=last['train_loss'],
            best_validation_loss=best['selection']['loss'],last_validation_loss=last['selection']['loss'],
            last_validation_AUPRC=last['selection']['AUPRC'],checkpoint_sha256=entry['checkpoint_sha256']))
        for code,score in m['validation'].items():
            rows.append(dict(method=cfg['candidate_id'],seed=cfg['seed'],combination=code,**score))
    validation=pd.DataFrame(rows);runs=pd.DataFrame(run_rows)
    summaries=[]
    for (method,code),group in validation.groupby(['method','combination']):
        check(sorted(group.seed.tolist())==SEEDS,'Validation summary omits fixed seeds')
        row=dict(method=method,combination=code,seeds=5)
        for metric in ('AUPRC','Brier','AUROC','F1','Sensitivity','Specificity','loss'):
            row[metric+'_mean']=float(group[metric].mean());row[metric+'_sample_sd']=float(group[metric].std(ddof=1))
        summaries.append(row)
    tables={'07_analysis/final_fit_validation_metrics.csv':validation,
            '07_analysis/final_fit_validation_summary.csv':pd.DataFrame(summaries),
            '07_analysis/final_fit_run_summary.csv':runs}
    artifacts={}
    for rel,frame in tables.items():
        check(not output(rel).exists(),'Report table already exists: '+rel)
        frame.to_csv(output(rel),index=False);artifacts[rel]=sha(ROOT/rel)
    groups=[]
    for family,group in runs.groupby('family'):
        check(sorted(group.seed.tolist())==SEEDS,'Run cost/curve summary lacks five seeds')
        groups.append(dict(method=family,seeds=5,training_seconds=float(group.seconds.sum()),
            best_epochs=group.sort_values('seed').best_epoch.astype(int).tolist(),
            epochs=group.sort_values('seed').epochs.astype(int).tolist(),
            terminal_overfitting_seeds=int(group.terminal_overfitting_sign.sum()),
            fusion_parameters=int(group.fusion_parameters.iloc[0]),total_parameters=int(group.total_parameters.iloc[0])))
    result=dict(status='COMPLETE',final_lock_sha256=expected_sha,core_fits=25,U13_fits=45,training_fits=70,
        all_runs_complete=True,all_five_seeds_retained=True,full_reference='weighted_fusion',
        validation_rows=read(ROOT/'03_processed/validation/manifest.json')['rows'],
        train_rows=read(ROOT/'03_processed/train/manifest.json')['rows'],
        train_positives=read(ROOT/'03_processed/train/manifest.json')['positives'],
        validation_positives=read(ROOT/'03_processed/validation/manifest.json')['positives'],
        test=read(ROOT/'07_analysis/complete_statistics.json'),groups=groups,artifacts=artifacts,
        terminal_overfitting_definition='Last epoch versus selected best epoch: lower train loss AND higher validation loss AND lower validation AUPRC. Descriptive only; not a new selection rule or claim of monotonic trends.',
        new_searches=0,reference_reselected=False,test_designation='historically exposed internal test')
    json_write(target,result,exclusive=True)
    print('FINAL_REPORT_DATA_COMPLETE_NO_MODEL_SELECTION',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--final-lock-sha',required=True)
    main(p.parse_args().final_lock_sha)
