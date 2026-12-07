"""Presentation count completion from pre-existing frozen base_reason, no rule change."""
from pathlib import Path
import pandas as pd,json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((R/'inventory/ADMISSION_BASE_LOCK.json').read_text(encoding='utf-8-sig'))
p=R/'data/admission_screening.parquet';before=sha(p)
assert before==lock['files']['admission_screening.parquet']
x=pd.read_parquet(p,columns=['subject_id','hadm_id','base_reason','label','label_known'])
assert len(x)==376126 and x.hadm_id.is_unique
order=['calendar_coverage_outside_or_uncertain','age_below18_or_unknown','outcome_unknown','death_timestamp_missing','death_at_or_before_t0','discharge_at_or_before_t0','previous_evaluation_patient','new_eligible']
assert set(x.base_reason).issubset(set(order))
rows=[{'reason':'protected_Symile_patient_initial_exclusion','admissions':int(lock['protected_patient_admissions_excluded_before_outcome_interpretation']),'patients':pd.NA,'final_death_label_count':pd.NA,'known_outcome_admissions':pd.NA,'unknown_outcome_admissions':pd.NA,'status':'recorded_count_only_outcomes_not_read'}]
for reason in order:
 g=x[x.base_reason==reason]
 rows.append({'reason':reason,'admissions':len(g),'patients':int(g.subject_id.nunique()),'final_death_label_count':int((g.label_known & g.label.eq(1)).sum()),'known_outcome_admissions':int(g.label_known.sum()),'unknown_outcome_admissions':int((~g.label_known).sum()),'status':'first_matching_reason_from_frozen_screening'})
out=R/'statistics/admission_first_exclusion_counts.csv';assert not out.exists();pd.DataFrame(rows).to_csv(out,index=False,encoding='utf-8-sig')
assert sum(r['admissions'] for r in rows)==lock['original_admissions']==431231
assert sha(p)==before
receipt={'status':'PASS','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source':str(p),'source_sha256':before,'source_rows_read':len(x),'read_columns':['subject_id','hadm_id','base_reason','label','label_known'],'original_admissions_count':431231,'protected_55105_outcomes_read':False,'mutually_exclusive_first_reason':True,'patient_counts_not_additive':True,'no_selection_rule_recomputed':True,'all_final_death_counts_are_outcome_not_by24h_death_counts':True,'output':str(out),'output_sha256':sha(out),'source_unchanged':True,'script_sha256':sha(Path(__file__))}
(R/'inventory/ADMISSION_EXCLUSION_TABLE_ACCEPTANCE.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(pd.DataFrame(rows).to_csv(index=False));print('PASS')
