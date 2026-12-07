from pathlib import Path
import sys,os,json,hashlib,zipfile,tarfile,io,ast,time,csv
from types import SimpleNamespace
import numpy as np,pandas as pd
from PIL import Image
import torch,torchvision.transforms as t,wfdb
sys.dont_write_bytecode=True
D=Path(r'C:\Users\bjyid\Desktop\Topic1投稿\topic1_final\mounted_raw_recheck_v1')
E=Path(r'E:\new topic1');F=Path(r'F:\mimic-cxr-jpg_2.0.0')
I=D/'inventory';I.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def write(name,x):
 (I/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def log(x): print(json.dumps(x,ensure_ascii=False),flush=True)
write('CXR_ECG_INVENTORY_PLAN_v2.json',dict(scope='Read-only source inventory, metadata schemas, archive directory coverage and deterministic sample decoding; no cohort construction, labels, predictions, training or inference',cxr_sample_rule='Two metadata-linked AP/PA samples per prefix where possible: first previously prepared candidate then first non-Symile noncandidate image; no performance-dependent selection',ecg_sample_rule='First three complete hea/dat records encountered in archive stream outside all Symile patient IDs; stop after these or 10000 members',source_code_sha256=sha(__file__),ecg_index='Reuse existing released record_list.csv; do not scan/decompress entire archive',source_paths=[str(F),r'G:\files_P13-P19',r'F:\mimic-iv-ecg-1.0.tar.gz']))
sym=next((E/'00_raw_readonly').glob('symile-mimic-*'))
excluded=set(pd.read_csv(sym/'symile_mimic_data.csv',usecols=['subject_id']).subject_id)
meta_path=F/'mimic-cxr-2.0.0-metadata.csv.gz'
meta=pd.read_csv(meta_path,low_memory=False)
meta['archive_prefix']='p'+meta.subject_id.astype(str).str[:2]
meta['relative_path']='files/'+meta.archive_prefix+'/p'+meta.subject_id.astype(str)+'/s'+meta.study_id.astype(str)+'/'+meta.dicom_id+'.jpg'
meta_paths=set(meta.relative_path)
expected='6a3748ce77724c0dfe7d2def8f47643e989e3bbf0795bc13b89c1578e1649d6b'
assert sha(meta_path)==expected
consttree=ast.parse((sym/'code/constants.py').read_text(encoding='utf8'))
const={n.targets[0].id:ast.literal_eval(n.value) for n in consttree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['IMAGENET_MEAN','IMAGENET_STD']}
source=sym/'code/process_and_save_tensors.py'
tree=ast.parse(source.read_text(encoding='utf8'));fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_cxr')
ns={'Image':Image,'t':t,**const};exec(compile(ast.Module(body=[fun],type_ignores=[]),str(source),'exec'),ns)
transform_source=E/'src/data/cxr_val_transform.py';tree=ast.parse(transform_source.read_text(encoding='utf8'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CXRValTransform')
tns={'torch':torch,'T':t,'imagenet_constants':lambda:(const['IMAGENET_MEAN'],const['IMAGENET_STD'])};exec(compile(ast.Module(body=[cls],type_ignores=[]),str(transform_source),'exec'),tns)
tf=tns['CXRValTransform']();torch.set_num_threads(2)
mean,std=[np.asarray(const[k],dtype='float32')[:,None,None] for k in ['IMAGENET_MEAN','IMAGENET_STD']]
old_candidates=pd.read_csv(E/'01_inventory/external_validation/all_admission_inventory_20260916/candidates_all_0_24.csv',usecols=['subject_id','hadm_id','cxr_path']).sort_values(['subject_id','hadm_id']).reset_index(drop=True)
decode=pd.read_csv(E/'supplementary_validation_cxr_early_v1/prepared/cxr_decode.csv',usecols=['candidate_row','hadm_id','cxr_path']).sort_values('candidate_row').reset_index(drop=True)
assert np.array_equal(decode.candidate_row.to_numpy(),np.arange(4345)) and np.array_equal(decode.hadm_id.to_numpy(),old_candidates.hadm_id.to_numpy()) and decode.cxr_path.tolist()==old_candidates.cxr_path.tolist()
old_arr=np.load(E/'supplementary_validation_cxr_early_v1/prepared/cxr_candidates.npy',mmap_mode='r')
assert len(old_candidates)==len(old_arr)==4345
class ZipRoot:
 def __init__(self,z):self.z=z
 def __truediv__(self,path):return io.BytesIO(self.z.read(path.removeprefix('files/')))
archives=[];samples=[];all_members=set()
with (I/'cxr_archive_members_v2.csv').open('w',newline='',encoding='utf8') as f:
 writer=csv.DictWriter(f,fieldnames=['archive','relative_path','bytes','compressed_bytes','CRC32']);writer.writeheader()
 for prefix in [f'p{i}' for i in range(10,20)]:
  p=(F/'files_P10-P12' if prefix in ['p10','p11'] else Path(r'G:\files_P13-P19'))/(prefix+'.zip')
  stat=p.stat()
  with zipfile.ZipFile(p) as z:
   jpg=[x for x in z.infolist() if not x.is_dir() and x.filename.lower().endswith('.jpg')]
   names=set()
   for x in jpg:
    rel='files/'+x.filename.removeprefix('files/')
    names.add(rel);writer.writerow(dict(archive=str(p),relative_path=rel,bytes=x.file_size,compressed_bytes=x.compress_size,CRC32=f'{x.CRC:08x}'))
   expected_paths=set(meta.loc[meta.archive_prefix==prefix,'relative_path'])
   archives.append(dict(path=str(p),bytes=stat.st_size,jpg_members=len(jpg),unique_jpg_paths=len(names),metadata_records=len(expected_paths),metadata_paths_missing=len(expected_paths-names),extra_paths=len(names-expected_paths),empty_jpg_members=sum(x.file_size==0 for x in jpg),duplicate_jpg_paths=len(jpg)-len(names)))
   all_members.update(names)
   old=old_candidates[old_candidates.cxr_path.str.startswith('files/'+prefix+'/')].head(1)
   chosen=[(int(idx),r.cxr_path,'previous_prepared_candidate') for idx,r in old.iterrows()]
   extra=meta[(meta.archive_prefix==prefix)&meta.ViewPosition.isin(['AP','PA'])&~meta.subject_id.isin(excluded)&~meta.relative_path.isin(old_candidates.cxr_path)].sort_values(['subject_id','study_id','dicom_id']).head(1)
   chosen.extend([(None,r.relative_path,'non_symile_source_sample') for r in extra.itertuples()])
   for old_idx,rel,kind in chosen:
    payload=z.read(rel.removeprefix('files/'))
    with Image.open(io.BytesIO(payload)) as im:
     im.load(); raw=np.asarray(im); shape=list(raw.shape); raw_min=int(raw.min());raw_max=int(raw.max());mode=im.mode
    a=ns['get_cxr'](SimpleNamespace(cxr_data_dir=ZipRoot(z),cxr_scale=320,cxr_crop=320),rel,'validation').numpy()
    b=tf(np.clip(a*std+mean,0,1)).numpy()
    c=tf(np.clip(ns['get_cxr'](SimpleNamespace(cxr_data_dir=ZipRoot(z),cxr_scale=320,cxr_crop=320),rel,'validation').numpy()*std+mean,0,1)).numpy()
    old_error=None if old_idx is None else float(np.max(np.abs(b-old_arr[old_idx])))
    samples.append(dict(path=rel,archive=str(p),kind=kind,source_bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),mode=mode,raw_shape=shape,raw_min=raw_min,raw_max=raw_max,official_shape=list(a.shape),model_input_shape=list(b.shape),finite=bool(np.isfinite(b).all()),repeat_bitwise_equal=bool(np.array_equal(b,c)),previous_cache_max_abs_error=old_error))
  assert p.stat().st_size==stat.st_size and p.stat().st_mtime_ns==stat.st_mtime_ns
  log(archives[-1])
write('CXR_ASSET_INVENTORY_v2.json',dict(version='MIMIC-CXR-JPG 2.0.0',version_basis='Local official README and SHA256SUMS metadata digest verified',metadata=dict(path=str(meta_path),sha256=expected,columns=[c for c in meta.columns if c not in ['archive_prefix','relative_path']],rows=len(meta),patients=int(meta.subject_id.nunique()),studies=int(meta.study_id.nunique()),view_counts=meta.ViewPosition.fillna('MISSING').value_counts().to_dict(),timestamp_fields=['StudyDate','StudyTime'],real_report_available_timestamp=False,subject_join='subject_id; study_id/dicom_id identify imaging; no hadm_id; admission matching requires subject and timestamp'),archives=archives,all_metadata_paths_present=meta_paths.issubset(all_members),samples=samples,route=dict(official_code=str(source),official_code_sha256=sha(source),evaluation='RGB -> torchvision Resize short edge320 -> CenterCrop320 -> ToTensor -> ImageNet normalize; reverse normalization -> existing deterministic Resize224/CenterCrop224/normalize',mainline_transform_code=str(transform_source),mainline_transform_sha256=sha(transform_source),uses_ast_of_actual_functions=True,training_NPY_note='Original train source used RandomCrop320; new evaluation follows existing deterministic nontrain route, not identical to randomized training images'),full_archive_crc_or_sha_not_performed=True))
rp=E/'03_processed/ecg/v1/quality_resolution/record_list.csv'
r=pd.read_csv(rp,low_memory=False)
rsha=sha(rp);assert rsha=='b6f113023e955406e924a9ce10c1108f3bf8080e14cfe2f3ba3a2e858ebb621b'
archive=Path(r'F:\mimic-iv-ecg-1.0.tar.gz');before=archive.stat();members=[];payloads={};decoded=[];sampledir=I/'ecg_samples';sampledir.mkdir(exist_ok=True)
with tarfile.open(archive,'r|gz') as tar:
 for i,m in enumerate(tar):
  if i%512==0:tar.members.clear()
  if i<20:members.append(dict(name=m.name,bytes=m.size,offset=m.offset_data))
  if m.isfile() and m.name.endswith(('.hea','.dat')):
   parts=Path(m.name).parts
   pid=int(parts[-3][1:])
   if pid not in excluded:
    key=m.name.rsplit('.',1)[0]
    payloads.setdefault(key,{})[m.name.rsplit('.',1)[1]]=tar.extractfile(m).read()
    if set(payloads[key])=={'hea','dat'}:
     stem=Path(key).name;out=sampledir/stem;out.mkdir(exist_ok=True)
     for ext,bb in payloads[key].items():(out/(stem+'.'+ext)).write_bytes(bb)
     rec=wfdb.rdrecord(str(out/stem),physical=True)
     match=r[r.study_id==int(stem)]
     decoded.append(dict(archive_base_member=key,subject_id=pid,study_id=int(stem),record_list_matches=len(match),record_list_subject_match=bool(len(match)==1 and int(match.iloc[0].subject_id)==pid),record_list_columns=list(r.columns),shape=list(rec.p_signal.shape),sample_rate=rec.fs,lead_names=rec.sig_name,units=rec.units,nan_count=int(np.isnan(rec.p_signal).sum()),inf_count=int(np.isinf(rec.p_signal).sum()),wfdb_version=wfdb.__version__,header_date=str(rec.base_date),header_time=str(rec.base_time),hea_sha256=hashlib.sha256(payloads[key]['hea']).hexdigest(),dat_sha256=hashlib.sha256(payloads[key]['dat']).hexdigest()))
     if len(decoded)==3:break
  if i>=10000:break
assert archive.stat().st_size==before.st_size and archive.stat().st_mtime_ns==before.st_mtime_ns
write('ECG_ASSET_INVENTORY_v2.json',dict(version='MIMIC-IV-ECG 1.0',archive=dict(path=str(archive),bytes=before.st_size,root_member_prefix='mimic-iv-ecg-1.0/',historical_sha256='a3d813970c2d5f9dfb1ba24836daceabd88440d222e8039662743557603e831b',full_hash_recomputed=False,first_members=members),record_list=dict(path=str(rp),sha256=rsha,columns=list(r.columns),rows=len(r),patients=int(r.subject_id.nunique()),studies=int(r.study_id.nunique()),nulls={str(k):int(v) for k,v in r.isna().sum().items()},source_of_original_release='Existing complete released record_list with same SHA in original inventory_summary.json'),samples=decoded,archive_members_consumed=i+1,full_extract=False,machine_measurements='Not located in beginning of tar; not required for waveform, lead names or ECG time because record_list/header provide them. No unverified assertion of its full archive availability.',coverage_limits='Record-list coverage is known; entire archive member inventory/payload readability has not been rescanned in this check. Existing mainline archives/candidate manifests supply historical partial verification.',no_model_or_outcome_access=True))
log(dict(status='COMPLETE',cxr_samples=len(samples),all_cxr_paths_present=meta_paths.issubset(all_members),ecg_records=len(r),ecg_samples=len(decoded),ecg_members_consumed=i+1))