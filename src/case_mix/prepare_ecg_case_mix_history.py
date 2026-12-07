"""Same official/preexisting ordered ECG quality function; descriptive scope requires no waveform cache."""
from pathlib import Path
import json,time,hashlib
import pandas as pd
import prepare_raw_ecg_candidates as v1
import prepare_ecg_prefetch as v2
from raw_preprocess_bridge import sha256
N=Path(__file__).resolve().parents[1]
def main():
 c=v1.load_candidates()
 plan={'status':'LOCKED_BEFORE_ECG_PREPARATION','scope':'S03 historical9605 only','rules':'unchanged v1 targeted extraction and v2 process_group_factory original quality+normalization; normalization only for usability validation, discard arrays','source_functions':{'prepare':sha256(v1.__file__),'process_group_factory_and_ordered_prefetch':sha256(v2.__file__)},'code_sha256':sha256(__file__),'candidate_sha256':sha256(v1.CANDIDATES),'workers':4,'prefetch':16,'tensor_cache_written':False,'training_or_inference':False}
 v1.write(N/'config/S03_ECG_SCOPE_LOCK.json',plan)
 files=v1.prepare(c);processor=v2.process_group_factory(c,files);groups=[g for _,g in c.groupby('hadm_id',sort=False)];rows=[];selected=[];start=time.perf_counter()
 for i,(q,chosen,arr) in v2.ordered_prefetch(lambda i:processor(groups[i]),range(len(groups)),workers=4,prefetch=16):
  rows.extend(q)
  if chosen is not None:
   chosen['normalized_array_sha256']=hashlib.sha256(arr.tobytes()).hexdigest();selected.append(chosen)
  del arr
  if (i+1)%500==0:print(json.dumps({'quality_groups':i+1,'selected':len(selected),'seconds':time.perf_counter()-start}),flush=True)
 q=pd.DataFrame(rows);s=pd.DataFrame(selected).sort_values('row_id')
 q.to_parquet(N/'data/ecg_quality_records.parquet',index=False);s.to_parquet(N/'data/ecg_selected.parquet',index=False)
 q[q.status.eq('hard_quality_rejected')].to_csv(N/'data/ecg_rejected_records.csv',index=False)
 missing=sorted(set(c.hadm_id)-set(s.hadm_id))
 pd.DataFrame({'hadm_id':missing,'reason':'all_0_24h_candidates_fail_original_quality'}).to_csv(N/'data/ecg_no_usable_admissions.csv',index=False)
 result={'status':'PASS','candidate_rows':len(c),'candidate_admissions':len(groups),'selected_admissions':len(s),'quality_rejected_records':int(q.status.eq('hard_quality_rejected').sum()),'not_read_after_earlier_quality_pass':int(q.status.eq('not_read_after_earlier_quality_pass').sum()),'no_usable_admissions':len(missing),'selected_sha256':sha256(N/'data/ecg_selected.parquet'),'quality_sha256':sha256(N/'data/ecg_quality_records.parquet'),'seconds':time.perf_counter()-start,'no_tensor_cache_or_model_inference':True,'code_sha256':sha256(__file__)}
 v1.write(N/'inventory/ECG_SELECTION_COMPLETE.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
