from pathlib import Path
import os,sys,json,csv,hashlib,collections,statistics,datetime
import torch,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
OUT=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/_work/p103_p120_p104_20261104/resources')
E=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT']); F=E/'mainline_retrain_v2'
OLD=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/_work/p107_p118_20261104/source_training')
MLP=Path(__import__('os').environ['TOPIC1_P105_P106_ROOT'])
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(n,v):
 (OUT/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def csvout(n,rows):
 with (OUT/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def tensors(x,prefix=''):
 if torch.is_tensor(x):yield prefix,x
 elif isinstance(x,dict):
  for k,v in x.items():yield from tensors(v,prefix+'/'+str(k))
 elif isinstance(x,(tuple,list)):
  for k,v in enumerate(x):yield from tensors(v,prefix+'/'+str(k))
def bytesof(items):return sum(t.numel()*t.element_size() for _,t in items)
def isbuffer(k):return k.endswith(('running_mean','running_var','num_batches_tracked'))
sourceaudit=read(OLD/'source_training_audit.json')
rows=[]; tensor_rows=[]; issues=[]; expected={}
for r in sourceaudit['checkpoint_rows']:
 role={'C2':'cxr','E0':'ecg','Labs':'labs'}[r['role']]
 rows.append(dict(role='frozen_source',method=role,seed=r['seed'],seed_label=r['seed_label'],path=r['checkpoint_path'],reference_sha256=r['checkpoint_sha256'],hash_basis='reused verified P1-07 audit; not recomputed in P1-20',manifest_path=r['manifest_path']))
reg=read(F/'07_analysis/core_run_registry.json')+read(F/'07_analysis/u13_run_registry.json')
for r in reg:
 rows.append(dict(role='fusion',method=r['candidate_id'],seed=r['seed'],seed_label=r['seed_label'],path=str(F/r['artifact_run']/'best.ckpt'),reference_sha256=r['checkpoint_sha256'],hash_basis='P1-20 recomputed against formal registry',manifest_path=str(F/r['artifact_run']/'run_manifest.json')))
mlpaudit=read(Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/_work/p105_p106_revision_20261102/mlp_audit/audit_p105.json'))
for i,r in enumerate(mlpaudit['runs'],1):
 p=MLP/f'p105_mlp/runs/shared_mask_mlp_seed{i:02}/best.ckpt'
 rows.append(dict(role='fusion',method='shared_masked_mlp',seed=r['seed'],seed_label=f'seed{i:02}',path=str(p),reference_sha256=r['checkpoint_sha256'],hash_basis='P1-20 recomputed against P1-05 audit',manifest_path=str(p.parent/'run_manifest.json')))
allow=[np._core.multiarray._reconstruct,np.ndarray,np.dtype,np.dtypes.UInt32DType,np._core.multiarray.scalar,np.dtypes.Float64DType]
for r in rows:
 p=Path(r['path']);st=p.stat()
 with torch.serialization.safe_globals(allow):c=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
 model=c['model']; role=r['method']; source=r['role']=='frozen_source'
 headprefix={'cxr':'backbone.fc.','ecg':'head.','labs':'mlp.output.'}.get(role,'NONEXISTENT')
 def unused(k):return (source and k.startswith(headprefix)) or k.endswith('null_token')
 active=[(k,t) for k,t in model.items() if not unused(k)]
 pars=[(k,t) for k,t in active if not isbuffer(k)]
 buffers=[(k,t) for k,t in active if isbuffer(k)]
 excluded=[(k,t) for k,t in model.items() if unused(k)]
 full=list(tensors(c))
 category={k:bytesof(list(tensors(v))) for k,v in c.items()}
 storage={int(t.untyped_storage().data_ptr()):int(t.untyped_storage().nbytes()) for _,t in full}
 r.update(file_bytes=st.st_size,file_mib=st.st_size/2**20,filesystem_device=st.st_dev,filesystem_file_id=str(st.st_ino),hardlink_count=st.st_nlink,is_symlink=p.is_symlink(),mtime_ns=st.st_mtime_ns,
  checkpoint_epoch=int(c['epoch']),checkpoint_keys=';'.join(c),active_parameters=sum(t.numel() for _,t in pars),active_parameter_bytes=bytesof(pars),embedding_or_fusion_buffer_elements=sum(t.numel() for _,t in buffers),buffer_bytes=bytesof(buffers),excluded_parameter_elements=sum(t.numel() for _,t in excluded),excluded_tensor_bytes=bytesof(excluded),stored_model_tensor_elements=sum(t.numel() for t in model.values()),stored_model_tensor_bytes=bytesof(list(model.items())),active_inference_tensor_bytes=bytesof(active),all_checkpoint_tensor_bytes=bytesof(full),unique_checkpoint_storage_bytes=sum(storage.values()),optimizer_tensor_bytes=category.get('optimizer',0),all_tensor_dtypes=';'.join(sorted({str(t.dtype) for _,t in full})),inference_tensor_dtypes=';'.join(sorted({str(t.dtype) for _,t in active})),teachers_in_model=any('teacher' in k.lower() for k in model),source_encoders_in_fusion_state=(not source and any(k.startswith('encoders.') for k in model)))
 if not source:
  actual=sha(p);r['current_sha256']=actual;r['hash_matches_reference']=actual==r['reference_sha256']
  if not r['hash_matches_reference']:issues.append('SHA mismatch '+str(p))
 else:r['current_sha256']='not recomputed';r['hash_matches_reference']='inherited P1-07 verification'
 r['checkpoint_tensor_categories']=category
 for k,t in model.items():tensor_rows.append(dict(checkpoint_path=str(p),seed=r['seed'],method=role,key=k,shape=str(tuple(t.shape)),dtype=str(t.dtype),elements=t.numel(),bytes=t.numel()*t.element_size(),category='excluded_head_or_null' if unused(k) else 'buffer' if isbuffer(k) else 'active_parameter'))
 if not source and (r['teachers_in_model'] or r['source_encoders_in_fusion_state']):issues.append('Unexpected embedded dependency '+str(p))
 # Read existing training summary; no model construction or forward execution.
 if not source:
  hist=read(p.parent/'history.json');h=hist[0]
  r['recorded_trainable_parameters']=h.get('trainable_parameters','not stored in history')
  if isinstance(r['recorded_trainable_parameters'],int) and r['recorded_trainable_parameters']!=r['active_parameters']:issues.append('Parameter mismatch '+str(p))
 else:r['recorded_trainable_parameters']='frozen for fusion; source-training scope differs'
 print('INSPECTED',r['method'],r['seed_label'],r['file_bytes'],r['active_parameters'],flush=True)
# Named-parameter payloads are a logical representation count; no export produced.
source_counts={m:next(r['active_parameters'] for r in rows if r['role']=='frozen_source' and r['method']==m) for m in ['cxr','ecg','labs']}
perseed=[]; teacherrows=[]
for i,seed in enumerate(range(20260904,20260909),1):
 sr=[r for r in rows if r['seed']==seed and r['role']=='frozen_source'];un=next(r for r in rows if r['seed']==seed and r['method']=='proposed');bank=[r for r in rows if r['seed']==seed and r['method'].startswith('combination_')];te=next(r for r in rows if r['seed']==seed and r['method']=='weighted_fusion')
 sums=lambda rr,k:sum(r[k] for r in rr)
 S=sums(sr,'active_parameters');I=sums(sr,'active_inference_tensor_bytes');A=sums(sr,'file_bytes');B=sums(bank,'active_parameters');BI=sums(bank,'active_inference_tensor_bytes');BA=sums(bank,'file_bytes')
 assert len(sr)==3 and len(bank)==7
 perseed.append(dict(seed=seed,source_unique_checkpoint_count=3,source_active_parameters=S,source_active_inference_tensor_bytes=I,source_full_checkpoint_bytes=A,unified_fusion_parameters=un['active_parameters'],unified_fusion_full_checkpoint_bytes=un['file_bytes'],unified_fusion_stored_model_tensor_bytes=un['stored_model_tensor_bytes'],unified_fusion_active_inference_tensor_bytes=un['active_inference_tensor_bytes'],separate_fusion_bank_parameters=B,separate_fusion_bank_full_checkpoint_bytes=BA,separate_fusion_bank_inference_tensor_bytes=BI,
 shared_unified_parameters=S+un['active_parameters'],shared_separate_parameters=S+B,shared_unified_inference_tensor_bytes=I+un['active_inference_tensor_bytes'],shared_separate_inference_tensor_bytes=I+BI,shared_unified_full_checkpoint_bytes=A+un['file_bytes'],shared_separate_full_checkpoint_bytes=A+BA,
 independent_required_modality_source_instances=12,independent_required_modality_parameters=4*S+B,independent_required_modality_inference_tensor_bytes=4*I+BI,independent_required_modality_full_checkpoint_logical_bytes=4*A+BA,
 ))
 manpath=F/f'03_processed/teachers/seed{i:02}/manifest.json';man=read(manpath);cache=manpath.parent/'train.npy'
 arr=np.load(cache,mmap_mode='r',allow_pickle=False)
 assert str(F/man['source']['checkpoint'])==te['path']
 teacherrows.append(dict(seed=seed,checkpoint_path=te['path'],checkpoint_sha256=te['reference_sha256'],same_as_weighted_baseline=True,additional_unique_checkpoint_count_if_baseline_retained=0,active_fusion_parameters=te['active_parameters'],active_tensor_bytes=te['active_inference_tensor_bytes'],full_checkpoint_bytes=te['file_bytes'],cache_path=str(cache),cache_file_bytes=cache.stat().st_size,cache_payload_bytes=int(arr.nbytes),cache_dtype=str(arr.dtype),cache_shape=list(arr.shape),cache_sha256=sha(cache),cache_sha_matches_manifest=sha(cache)==man['sha256'],manifest_path=str(manpath),training_only_for_student=True,student_inference_teacher_count=0))
methods=[]
for method in sorted({r['method'] for r in rows}):
 rr=[r for r in rows if r['method']==method]
 methods.append(dict(method=method,role=rr[0]['role'],seeds=len(rr),active_parameters=sorted({r['active_parameters'] for r in rr}),excluded_parameters=sorted({r['excluded_parameter_elements'] for r in rr}),model_tensor_bytes=sorted({r['stored_model_tensor_bytes'] for r in rr}),active_inference_tensor_bytes=sorted({r['active_inference_tensor_bytes'] for r in rr}),full_checkpoint_bytes_by_seed={r['seed_label']:r['file_bytes'] for r in rr},all5_checkpoint_bytes=sum(r['file_bytes'] for r in rr)))
ident=collections.defaultdict(list);hashes=collections.defaultdict(list)
for r in rows:ident[(r['filesystem_device'],r['filesystem_file_id'])].append(r['path']);hashes[r['reference_sha256']].append(r['path'])
reuse=[]
for r in reg:
 man=read(F/r['artifact_run']/'run_manifest.json')
 for m,s in man.get('sources',{}).items():reuse.append(dict(fusion_path=str(F/r['artifact_run']/'best.ckpt'),seed=r['seed'],modality=m,source_path=str(E/s['checkpoint']),sha256=s['checkpoint_sha256']))
# Match actual source identities to the same-seed canonical source rows.
lookup={(r['seed'],r['method']):r for r in rows if r['role']=='frozen_source'}
for v in reuse:
 s=lookup[v['seed'],v['modality']]
 if v['source_path']!=s['path'] or v['sha256']!=s['reference_sha256']:issues.append('Source identity mismatch '+v['fusion_path'])
summary=dict(created=datetime.datetime.now().astimezone().isoformat(),scope='Read-only selected best-checkpoint inventory for current Table A5A; 15 frozen-source + 75 fusion files. Teacher roles alias five weighted baseline files. Not entire project storage.',no_training=True,no_forward_inference=True,no_checkpoint_export=True,torch_loading='weights_only=True, mmap=True, cpu; only NumPy reconstruct/ndarray/dtype scalar allowlist; no project imports',source_counts=source_counts,methods=methods,per_seed=perseed,teacher=teacherrows,
 filesystem=dict(audited_checkpoint_paths=len(rows),unique_file_identities=len(ident),duplicate_audited_paths_by_identity=[v for v in ident.values() if len(v)>1],same_hash_groups=[v for v in hashes.values() if len(v)>1],hardlinked_files=[{'path':r['path'],'link_count':r['hardlink_count']} for r in rows if r['hardlink_count']>1],source_manifest_references_checked=len(reuse),unique_source_reference_paths=len({v['source_path'] for v in reuse})),issues=issues,
 limitations=['Byte counts use logical file length, not allocated disk space. Existing best checkpoints include optimizer/training metadata and RNG states.','Inference tensor bytes sum required model parameters and registered buffers, excluding source classifiers and the inactive NULL token; no inference package was exported or measured.','Independent packaging values are logical replication scenarios; they are not additional files found on disk. Each modality occurs in four of seven nonempty routes; required-modality bundles contain 12 source instances total.','No runtime resident memory, activation memory, latency, throughput, FLOPs, energy or deployment-cost claim follows from this inventory.','Five seeds are distinct fits, not a required five-model ensemble. No teacher is a student inference dependency.','Source SHA values reuse the P1-07 verified audit; fusion SHA values were recomputed now. Global duplicate copies elsewhere on disk and last checkpoints are outside this selected-inventory scope.'])
write('resource_inventory.json',summary)
write('checkpoint_records.json',rows)
csvout('checkpoint_inventory.csv',[{k:v for k,v in r.items() if k!='checkpoint_tensor_categories'} for r in rows])
csvout('model_tensor_inventory.csv',tensor_rows)
csvout('per_seed_resource_scenarios.csv',perseed)
csvout('teacher_inventory.csv',teacherrows)
csvout('source_reference_reuse.csv',reuse)
write('audit_inputs_sha256.json',[{'path':str(p),'sha256':sha(p)} for p in [Path(__file__),OLD/'source_training_audit.json',F/'07_analysis/core_run_registry.json',F/'07_analysis/u13_run_registry.json',F/'src/encoders.py',F/'src/masked_transformer.py',F/'src/u13_models.py',F/'src/teacher_cache.py',F/'src/trainer.py',F/'src/data_access.py']])
print('SUMMARY',json.dumps({'checkpoints':len(rows),'unique_file_identities':len(ident),'hardlinks':summary['filesystem']['hardlinked_files'],'issues':issues,'first_seed':perseed[0]},ensure_ascii=False))
