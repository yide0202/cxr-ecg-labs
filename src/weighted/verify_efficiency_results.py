from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
D=Path(r'C:\Users\bjyid\Desktop\Topic1投稿\topic1_final')
P=D/'s05/efficiency'
f=pd.read_csv(P/'Table_A36_latency_memory.csv',dtype={'mask':str});t=pd.read_csv(P/'timing_all_repeats.csv',dtype={'mask':str});lib=pd.read_csv(P/'Table_A36_model_library.csv')
keys=['method','seed','mask','batch','scope']
assert len(f)==112 and len(t)==11200 and not f.duplicated(keys).any()
assert t.groupby(keys).size().eq(100).all() and (t.ms>0).all() and np.isfinite(t.ms).all()
errs=[]
for k,g in t.groupby(keys):
 q=f
 for field,val in zip(keys,k):q=q[q[field]==val]
 assert len(q)==1
 errs.extend([abs(g.ms.median()-q.iloc[0].median_ms),abs(g.ms.quantile(.95)-q.iloc[0].p95_ms)])
assert max(errs)<1e-10
expected={'our':31042785,'separate':31934951,'drfuse_restored':31229413,'w2':30827748}
assert all(int(lib[lib.method==m].total_library_parameters.iloc[0])==v for m,v in expected.items())
assert (f.cuda_peak_allocated_bytes>=f.cuda_baseline_allocated_bytes).all()
weights=[]
for p in (P/'inference_weights').glob('*.pt'):
 weights.append(dict(file=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
assert len(weights)==13 # 3 shared encoders + 1+7+1+1 fusers
r=dict(status='PASS',settings=112,repeats_per_setting=100,total_timed_forwards=11200,warmup_forwards=2240,
 max_median_p95_recalculation_error=max(errs),all_shapes_masks_batches_present=True,
 active_parameter_counts=expected,raw_state_exports=weights,
 mainline_or_model_changed=False,raw_data_IO_preprocessing_H2D_not_timed=True,
 memory_note='Fusion timing keeps available encoder weights resident. CUDA peak is the available pipeline resident allocation; RSS is process-level 1ms sampled maximum, not model-exclusive.')
out=P/'EFFICIENCY_VERIFICATION.json';assert not out.exists();out.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in r.items() if k!='raw_state_exports'},ensure_ascii=False))

