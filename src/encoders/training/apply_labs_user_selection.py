"""Record explicit user authorization without rewriting historical experiments."""
import json,shutil
from datetime import datetime,timezone
import pandas as pd
import yaml
from src.data.features_checks import ROOT
from src.training.ecg_filter_loader import digest
from src.training.trainer import write_json

def main():
    gate_path=ROOT/'01_inventory/u09/step72_acceptance.json'
    table_path=ROOT/'09_tables/labs_model_selection.csv'
    audit=ROOT/'01_inventory/u09/labs_audit'
    approval_path=audit/'step72_user_selection.json'
    gate=json.loads(gate_path.read_text())
    if gate['status']!='BLOCKED_PENDING_USER_DECISION' or approval_path.exists():
        raise RuntimeError('Approval is one-time and requires the preserved blocked state')
    if digest(table_path)!=gate['table_sha256']:raise ValueError('Selection table changed')
    selected='labs_seed01_weight1'
    config=yaml.safe_load((ROOT/'06_runs'/selected/'config.yaml').read_text())
    if config['loss']!='weighted_bce' or config['pos_weight']!=1.0:
        raise ValueError('Selected configuration is not ordinary BCE with weight 1')
    table=pd.read_csv(table_path)
    if (table.run_id==selected).sum()!=1:raise ValueError('Selected row not unique')
    for source,name in [(gate_path,'step72_pending_user_decision.json'),(table_path,'step72_pending_user_decision.csv')]:
        target=audit/name
        if target.exists():raise FileExistsError(target)
        shutil.copy2(source,target)
    approval=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
        user_instruction='选普通BCE、类别权重1，同时保留敏感度偏低的说明，继续第73–74步及最终Excel、Word报告',
        selected_run=selected,loss='ordinary BCEWithLogitsLoss, pos_weight=1',
        decision_scope='Joint validation AUPRC/Brier review before five-seed continuation or test evaluation.',
        preserved_warning='Fixed threshold 0.5 validation sensitivity 0.1320754716981132; no threshold tuning or calibration.',
        blocked_gate_sha256=digest(gate_path),blocked_table_sha256=digest(table_path),
        selected_config_sha256=digest(ROOT/'06_runs'/selected/'config.yaml'),test_evaluations=0)
    write_json(approval_path,approval)
    table['selected']=table.run_id==selected
    table['final_selection_status']='USER_APPROVED_BCE_WEIGHT1'
    table['locked_for_step73']=table['selected']
    table.to_csv(table_path,index=False)
    gate['prior_block_reason']=gate.pop('reason')
    gate.update(status='PASS',selected_run=selected,joint_selection_status='USER_APPROVED',
        requires_user_decision=False,selection_metric='Joint validation AUPRC/Brier review, explicit user-approved BCE weight 1',
        selection_approval=str(approval_path.relative_to(ROOT)).replace('\\','/'),
        selection_approval_sha256=digest(approval_path),table_sha256=digest(table_path))
    gate['brier_review'].update(selected_brier=0.0937617642020806,selected_brier_rank=1,
        decision='User chose ordinary BCE weight 1 after reviewing AUPRC/Brier tradeoff; retain fixed-0.5 low-sensitivity limitation.')
    write_json(gate_path,gate)
    print(json.dumps(dict(status='PASS',selected_run=selected,approval_sha256=digest(approval_path)),ensure_ascii=False))

if __name__=='__main__':main()
