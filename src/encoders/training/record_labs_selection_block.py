"""Record unresolved step72 joint-metric choice; preserve original ranking evidence."""
import json,shutil
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,brier_score_loss
from src.data.features_checks import ROOT
from src.training.ecg_filter_loader import digest
from src.training.trainer import write_json

def main():
    gate_path=ROOT/'01_inventory/u09/step72_acceptance.json'
    table_path=ROOT/'09_tables/labs_model_selection.csv'
    previous=json.loads(gate_path.read_text());table=pd.read_csv(table_path)
    if previous['status']!='PASS' or digest(table_path)!=previous['table_sha256']:
        raise ValueError('Unexpected ranking state; do not overwrite')
    ranked=table[table.selected].iloc[0]
    calibrated=table.sort_values(['validation_Brier','run_id']).iloc[0]
    policy=json.loads((ROOT/'05_configs/class_balance_policy.json').read_text())
    prior=policy['positive']/policy['fit_rows']
    evidence=[];reference=None
    for row in [ranked,calibrated]:
        frame=pd.read_parquet(ROOT/'06_runs'/row.run_id/'predictions.parquet')
        if set(frame.split)!={'validation'}:raise ValueError('Unexpected prediction split')
        if reference is not None and not (frame.sample_id_hash.equals(reference.sample_id_hash) and frame.label.equals(reference.label)):
            raise ValueError('Candidate alignment mismatch')
        reference=frame
        ap=average_precision_score(frame.label,frame.probability);brier=brier_score_loss(frame.label,frame.probability)
        if not np.isclose(ap,row.validation_AUPRC,rtol=0,atol=1e-12) or not np.isclose(brier,row.validation_Brier,rtol=0,atol=1e-12):
            raise ValueError('Candidate metric mismatch')
        evidence.append(dict(run_id=row.run_id,validation_AUPRC=ap,validation_Brier=brier,
            validation_Sensitivity=float(row.validation_Sensitivity),
            mean_probability=float(frame.probability.mean()),actual_prevalence=float(frame.label.mean())))
    baseline=brier_score_loss(reference.label,np.full(len(reference),prior))
    audit=ROOT/'01_inventory/u09/labs_audit';audit.mkdir(exist_ok=True)
    for source,name in [(gate_path,'step72_before_joint_review.json'),(table_path,'step72_before_joint_review.csv'),
            (ROOT/'src/training/run_labs_selection.py','run_labs_selection_at_ranking.py')]:
        dest=audit/name
        if dest.exists():raise FileExistsError('Joint review backup already exists')
        shutil.copy2(source,dest)
    table=table.rename(columns={'selected':'auprc_rank_selected'})
    table['selected']=False
    table['final_selection_status']='PENDING_USER_DECISION'
    table['locked_for_step73']=False
    table['train_prior_constant_Brier']=baseline
    table.to_csv(table_path,index=False)
    gate={**previous,'status':'BLOCKED_PENDING_USER_DECISION','selected_run':None,
        'auprc_ranked_run':str(ranked.run_id),'minimum_brier_run':str(calibrated.run_id),
        'execution_status':'PASS','joint_selection_status':'PENDING_USER_DECISION',
        'reason':'Step72 requires joint AUPRC/Brier review. The highest-AUPRC candidate has the worst Brier among the seven trials and exceeds the train-prior constant prediction Brier. The protocol does not quantify an acceptable tradeoff. Do not unilaterally replace the predeclared primary-metric choice or proceed to step73.',
        'candidate_evidence':evidence,'train_prior_constant_Brier':baseline,
        'proposed_alternative':str(calibrated.run_id),
        'alternative_limit':'Its fixed-0.5 sensitivity is low. No threshold adjustment or calibration has been performed.',
        'requires_user_decision':True,'step73_launched':False,'test_evaluations':0,
        'table_sha256':digest(table_path),
        'original_ranking_gate':'01_inventory/u09/labs_audit/step72_before_joint_review.json',
        'original_ranking_table':'01_inventory/u09/labs_audit/step72_before_joint_review.csv'}
    write_json(gate_path,gate)
    print(json.dumps(dict(step72=gate['status'],training_runs=7,candidates=evidence,
        train_prior_constant_Brier=baseline,step73_launched=False),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
