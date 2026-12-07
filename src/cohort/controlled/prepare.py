"""New cohort glue. Reuses official/previously trained preprocessing without fit."""
from common import *
import argparse, io, pickle, zipfile, traceback
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd

def candidates():
    c = pd.read_csv(INV/'candidates_all_0_24.csv')
    for col in ('admittime','dischtime','deathtime','observation_end','cxr_time','ecg_time'):
        c[col] = pd.to_datetime(c[col])
    assert len(c)==4345 and c.hadm_id.is_unique
    # Independently check the approved 0-72h earliest-CXR rule against existing inventory.
    x = pd.read_csv(INV/'cxr_in_admission_records.csv')
    x = x[x.hadm_id.isin(c.hadm_id) & x.cxr_time_hours.between(0,72)]
    x = x.sort_values(['hadm_id','cxr_time','cxr_dicom_id']).drop_duplicates('hadm_id').set_index('hadm_id')
    assert c.cxr_path.tolist()==x.loc[c.hadm_id,'cxr_path'].tolist()
    return c.sort_values(['subject_id','hadm_id']).reset_index(drop=True)

def labs(c):
    dest=HERE/'prepared/labs_window.parquet'
    if dest.exists(): return
    from isal import igzip
    clip=read(LAB/'labs_clipping.json'); ids=clip['feature_itemids']
    cols=['labevent_id','subject_id','hadm_id','itemid','charttime','storetime','valuenum','valueuom']
    # Check null-hadm uniqueness against ALL admissions of these patients, not only target admissions.
    with zipfile.ZipFile(__import__('os').environ['TOPIC1_MIMIC_IV_ARCHIVE']) as z:
        import gzip
        with z.open('mimic-iv-2.2/hosp/admissions.csv.gz') as f, gzip.GzipFile(fileobj=f) as g:
            a=pd.read_csv(g,usecols=['subject_id','hadm_id','admittime','dischtime','deathtime'])
    a=a[a.subject_id.isin(c.subject_id)].copy()
    for col in ('admittime','dischtime','deathtime'): a[col]=pd.to_datetime(a[col])
    a['observation_end']=a[['dischtime','deathtime']].min(axis=1)
    keys=a[['subject_id','hadm_id','admittime','observation_end']]
    parts=[]; scanned=0; ambiguous=0
    raw=BASE/'00_raw_readonly/labevents.csv.gz'
    with igzip.open(raw,'rt',encoding='utf-8') as f:
        for chunk in pd.read_csv(f,usecols=cols,chunksize=1_000_000,low_memory=False):
            scanned+=len(chunk)
            x=chunk[chunk.subject_id.isin(c.subject_id) & chunk.itemid.isin(ids) & np.isfinite(chunk.valuenum)].copy()
            if len(x):
                for col in ('charttime','storetime'): x[col]=pd.to_datetime(x[col],errors='raise')
                x=x.rename(columns={'hadm_id':'source_hadm_id'})
                direct=x[x.source_hadm_id.isin(c.hadm_id)].merge(keys,left_on=['subject_id','source_hadm_id'],right_on=['subject_id','hadm_id'],validate='many_to_one')
                null=x[x.source_hadm_id.isna()].merge(keys,on='subject_id')
                null=null[(null.charttime>=null.admittime)&(null.charttime<null.observation_end)]
                dup=null.labevent_id.duplicated(keep=False); ambiguous+=int(null.loc[dup,'labevent_id'].nunique())
                null=null[~dup & null.hadm_id.isin(c.hadm_id)]
                matched=pd.concat([direct,null],ignore_index=True)
                matched['hours_from_admit']=(matched.charttime-matched.admittime).dt.total_seconds()/3600
                matched=matched[matched.hours_from_admit.between(0,24)&(matched.charttime<matched.observation_end)]
                if len(matched): parts.append(matched)
            if scanned%10_000_000==0: log('labs_scan',source_rows=scanned,retained=sum(map(len,parts)))
    x=pd.concat(parts,ignore_index=True)
    assert not x.duplicated(['hadm_id','labevent_id']).any()
    x['source_unit']=x.valueuom.fillna('<NOT_RECORDED>').astype(str).str.strip()
    x.loc[x.source_unit.eq(''),'source_unit']='<NOT_RECORDED>'
    table=pd.read_csv(LAB/'labs_unit_conversion.csv')
    x=x.merge(table[['itemid','source_unit','target_unit','multiplier','offset']],on=['itemid','source_unit'],how='left',validate='many_to_one')
    x['harmonized_value']=x.valuenum*x.multiplier+x.offset
    unknown=x[x.multiplier.isna()].groupby(['itemid','source_unit']).size().rename('events').reset_index()
    unknown.to_csv(HERE/'prepared/unknown_lab_units.csv',index=False)
    x.to_parquet(dest,index=False)
    write('prepared/labs_scan.json',dict(source_rows=scanned,retained_events=len(x),ambiguous_null_hadm_events=ambiguous,
          unknown_unit_events=int(x.multiplier.isna().sum()),raw_source=str(raw),raw_size=raw.stat().st_size))
    log('labs_complete',source_rows=scanned,retained=len(x),unknown_units=int(x.multiplier.isna().sum()))

def ecg(c):
    dest=HERE/'prepared/ecg_complete.json'
    if dest.exists(): return
    import wfdb
    from sklearn.preprocessing import StandardScaler
    from ecg_preprocessing import reorder,fixed_length,ORDER
    from ecg_pipeline import normalize
    cfg=read(BASE/'03_processed/ecg/v2_g3/ecg_normalization.json')
    assert cfg['lead_order']==ORDER and cfg['fit_split']=='train'
    s=StandardScaler();s.mean_=np.asarray(cfg['mean_mV']);s.var_=np.asarray(cfg['variance_mV2'])
    s.scale_=np.asarray(cfg['std_mV']);s.n_features_in_=12;s.n_samples_seen_=np.int64(cfg['timepoints_per_lead'])
    e=pd.read_csv(INV/'ecg_in_admission_records.csv')
    e=e[e.hadm_id.isin(c.hadm_id)&e.ecg_time_hours.between(0,24)].sort_values(['hadm_id','ecg_time','ecg_study_id'])
    groups={int(h):g for h,g in e.groupby('hadm_id')}
    arr=np.lib.format.open_memmap(HERE/'prepared/ecg_candidates.npy',mode='w+',dtype='float32',shape=(len(c),12,5000))
    arr[:]=np.nan; records=[]; rejected=[]
    for i,row in enumerate(c.itertuples(index=False)):
        chosen=None
        for r in groups[int(row.hadm_id)].itertuples(index=False):
            rec=wfdb.rdrecord(str(ECGROOT/r.ecg_path),physical=True,return_res=32)
            if rec.record_name!=str(r.ecg_study_id): raise ValueError('ECG record identity differs')
            if rec.units!=['mV']*12: raise ValueError('Unexpected ECG units; no invented conversion')
            x,action,original=fixed_length(reorder(rec),rec.fs)
            if not np.isfinite(x).all() or np.any(np.all(x==0,axis=1)):
                rejected.append(dict(hadm_id=int(row.hadm_id),ecg_path=r.ecg_path,reason='nonfinite_or_any_zero_lead'))
                continue
            arr[i]=normalize(x,s)
            chosen=dict(candidate_row=i,hadm_id=int(row.hadm_id),ecg_path=r.ecg_path,ecg_study_id=int(r.ecg_study_id),ecg_time=r.ecg_time,
                        ecg_time_hours=float(r.ecg_time_hours),length_action=action)
            break
        if chosen: records.append(chosen)
        if (i+1)%500==0: log('ecg',processed=i+1,total=len(c))
    arr.flush();del arr
    pd.DataFrame(records).to_csv(HERE/'prepared/ecg_selected.csv',index=False)
    pd.DataFrame(rejected,columns=['hadm_id','ecg_path','reason']).to_csv(HERE/'prepared/ecg_rejected_records.csv',index=False)
    write(dest,dict(selected=len(records),rejected_records=len(rejected)))
    log('ecg_complete',selected=len(records),rejected_records=len(rejected))

def cxr(c):
    dest=HERE/'prepared/cxr_complete.json'
    if dest.exists(): return
    import ast, torch
    from PIL import Image
    import torchvision.transforms as t
    from src.data.cxr_reader import imagenet_constants
    from src.data.cxr_val_transform import CXRValTransform
    torch.set_num_threads(2)
    # Execute the exact distributed get_cxr AST, without unrelated CLI/tqdm imports.
    # No algorithm is retyped or rewritten. Its path adapter supplies an in-memory ZIP member.
    source=SYM/'code/process_and_save_tensors.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='get_cxr')
    constants=imagenet_constants()
    namespace=dict(Image=Image,t=t,IMAGENET_MEAN=constants[0],IMAGENET_STD=constants[1])
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
    get_cxr=namespace['get_cxr']
    class ZipRoot:
        def __init__(self,z): self.z=z
        def __truediv__(self,path): return io.BytesIO(self.z.read(path.removeprefix('files/')))
    mean,std=[np.asarray(v,dtype=np.float32)[:,None,None] for v in imagenet_constants()]
    transform=CXRValTransform()
    arr=np.lib.format.open_memmap(HERE/'prepared/cxr_candidates.npy',mode='w+',dtype='float32',shape=(len(c),3,224,224))
    arr[:]=np.nan; records=[]
    for prefix,group in c.groupby(c.cxr_path.str.split('/').str[1],sort=True):
        folder=Path(__import__('os').environ['TOPIC1_CXR_PART1_ROOT']) if prefix in ('p10','p11','p12') else Path(__import__('os').environ['TOPIC1_CXR_PART2_ROOT'])
        with zipfile.ZipFile(folder/(prefix+'.zip')) as z:
            args=SimpleNamespace(cxr_data_dir=ZipRoot(z),cxr_scale=320,cxr_crop=320)
            for i,row in group.iterrows():
                try:
                    normalized=get_cxr(args,row.cxr_path,'test').numpy()
                    pixels=np.clip(normalized*std+mean,0,1)
                    result=transform(pixels).numpy()
                    assert result.shape==(3,224,224) and np.isfinite(result).all()
                    arr[i]=result
                    records.append(dict(candidate_row=int(i),hadm_id=int(row.hadm_id),cxr_path=row.cxr_path,success=True,error=''))
                except (OSError,KeyError,ValueError) as exc:
                    records.append(dict(candidate_row=int(i),hadm_id=int(row.hadm_id),cxr_path=row.cxr_path,success=False,error=repr(exc)))
                if len(records)%500==0: log('cxr',decoded=len(records),total=len(c))
    arr.flush();del arr
    pd.DataFrame(records).sort_values('candidate_row').to_csv(HERE/'prepared/cxr_decode.csv',index=False)
    write(dest,dict(images=len(records),successful=sum(r['success'] for r in records)))
    log('cxr_complete',images=len(records),successful=sum(r['success'] for r in records))

def freeze(c):
    if (HERE/'DATA_LOCK.json').exists(): raise FileExistsError('Data already frozen; do not overwrite')
    from repair_temporal_labs import select_available
    from src.data.mask_generator import missing_rate_masks,mask_digest
    x=pd.read_parquet(HERE/'prepared/labs_window.parquet')
    # This is the existing charttime anchor, then the unchanged G3 storetime gate.
    first=x.sort_values(['hadm_id','itemid','charttime','labevent_id'],kind='stable').drop_duplicates(['hadm_id','itemid'])
    completion=first.groupby('hadm_id').charttime.max()
    e=pd.read_csv(HERE/'prepared/ecg_selected.csv').set_index('hadm_id')
    d=pd.read_csv(HERE/'prepared/cxr_decode.csv').set_index('hadm_id')
    c['candidate_row']=np.arange(len(c))
    for col in ('ecg_path','ecg_study_id','ecg_time','ecg_time_hours'): c[col]=c.hadm_id.map(e[col])
    c['ecg_time']=pd.to_datetime(c.ecg_time)
    c['labs_completion_time']=c.hadm_id.map(completion)
    c['analysis_anchor']=c[['ecg_time','cxr_time','labs_completion_time']].max(axis=1)
    checked,selected=select_available(x,c)
    missing=~c.hadm_id.isin(selected.hadm_id)
    conditions={'no_usable_ecg':~c.hadm_id.isin(e.index),'cxr_decode_failed':~c.hadm_id.map(d.success).fillna(False),
                'no_lab_available_at_fixed_anchor':missing,'invalid_anchor':c.analysis_anchor.isna()|c.analysis_anchor.ge(c.observation_end)}
    exclusions=[];excluded=np.zeros(len(c),bool)
    for reason,mask in conditions.items():
        part=c.loc[mask,['subject_id','hadm_id','hospital_expire_flag']].copy();part['reason']=reason
        exclusions.append(part);excluded|=mask.to_numpy()
    pd.concat(exclusions).to_csv(HERE/'prepared/cohort_exclusions.csv',index=False)
    c=c[~excluded].copy().reset_index(drop=True)
    c['sample_id']='SUPP-CXR-EARLY-'+c.hadm_id.astype(str)
    c['sample_id_hash']=[hashlib.sha256(s.encode()).hexdigest() for s in c.sample_id]
    c['split']='supplementary_validation'
    c['anchor_hours']=(c.analysis_anchor-c.admittime).dt.total_seconds()/3600
    c['comparison_anchor']=c.analysis_anchor
    selected=selected[selected.hadm_id.isin(c.hadm_id)].copy()
    sym=pd.read_csv(SYM/'symile_mimic_data.csv',low_memory=False)
    overlap={col:len(set(c[col])&set(sym[col])) for col in ('subject_id','hadm_id','cxr_path','cxr_dicom_id','cxr_study_id','ecg_path','ecg_study_id')}
    assert not any(overlap.values()),overlap
    assert (selected.charttime<=selected.analysis_anchor).all() and (selected.storetime<=selected.analysis_anchor).all()
    assert (c.analysis_anchor<c.observation_end).all() and c.hadm_id.is_unique
    clip=read(LAB/'labs_clipping.json');ids=clip['feature_itemids']
    with (LAB/'labs_scaler.pkl').open('rb') as f: scaler=pickle.load(f)
    assert scaler['feature_itemids']==ids and scaler['clipping_sha256']==sha(LAB/'labs_clipping.json')
    raw=selected.pivot(index='hadm_id',columns='itemid',values='harmonized_value').reindex(index=c.hadm_id,columns=ids).to_numpy(float)
    lo=np.array([v['lower_bound'] for v in clip['features']]); hi=np.array([v['upper_bound'] for v in clip['features']])
    observed=np.isfinite(raw)
    assert observed.any(axis=1).all()
    features=np.concatenate([scaler['pipeline'].transform(np.clip(raw,lo,hi)).astype('float32'),observed.astype('float32')],axis=1)
    assert features.shape==(len(c),100) and np.isfinite(features).all()
    dest=HERE/'data';dest.mkdir(exist_ok=True)
    c.to_parquet(dest/'cohort.parquet',index=False);c.to_csv(dest/'cohort.csv',index=False)
    selected.to_parquet(dest/'labs_selected.parquet',index=False)
    np.save(dest/'labs.npy',features,allow_pickle=False);np.save(dest/'labs_raw.npy',raw,allow_pickle=False)
    for modality in ('cxr','ecg'):
        src=np.load(HERE/f'prepared/{modality}_candidates.npy',mmap_mode='r')
        out=np.lib.format.open_memmap(dest/f'{modality}.npy',mode='w+',dtype='float32',shape=(len(c),*src.shape[1:]))
        for start in range(0,len(c),64):
            block=np.array(src[c.candidate_row.iloc[start:start+64].to_numpy()],copy=True)
            assert np.isfinite(block).all();out[start:start+len(block)]=block
        out.flush();del out,src
    pd.DataFrame({'itemid':ids,'observed':observed.sum(0),'missing_rate':1-observed.mean(0),
                  'clipped':((raw<lo)|(raw>hi)).sum(0)}).to_csv(dest/'labs_feature_summary.csv',index=False)
    keys=c.sample_id_hash.tolist();payload={};digests={}
    for rate in RATES:
        mask=missing_rate_masks(keys,rate,seed=20260904);payload[f'rate_{rate:.1f}']=mask;digests[str(rate)]=mask_digest(keys,mask)
    np.savez(dest/'masks.npz',sample_id_hash=np.array(keys),**payload)
    sources=[HERE/'PROTOCOL.md',Path(__file__),HERE/'common.py',MAIN/'FINAL_MAINLINE_RETRAIN_V2_LOCK.json',
             LAB/'labs_unit_conversion.csv',LAB/'labs_clipping.json',LAB/'labs_scaler.pkl',
             BASE/'03_processed/ecg/v2_g3/ecg_normalization.json',SYM/'code/process_and_save_tensors.py',
             BASE/'src/data/cxr_reader.py',BASE/'src/data/cxr_val_transform.py',BASE/'src/data/ecg_preprocessing.py',
             BASE/'src/data/ecg_pipeline.py',BASE/'src/data/repair_g3_labs.py',BASE/'src/data/mask_generator.py',
             INV/'candidates_all_0_24.csv']
    summary=dict(status='FROZEN_BEFORE_MODEL_INFERENCE',admissions=len(c),patients=int(c.subject_id.nunique()),deaths=int(c.hospital_expire_flag.sum()),
                 mortality_rate=float(c.hospital_expire_flag.mean()),initial_candidates=4345,excluded_admissions=int(excluded.sum()),
                 exclusion_reasons={k:int(v.sum()) for k,v in conditions.items()},symile_overlap=overlap,
                 cxr_time_hours={str(k):float(v) for k,v in c.cxr_time_hours.quantile([0,.5,1]).items()},
                 anchor_hours={str(k):float(v) for k,v in c.anchor_hours.quantile([0,.5,1]).items()},
                 fitting_on_new_data=False,mask_digests=digests,source_files={str(p):sha(p) for p in sources},
                 data_files={p.relative_to(HERE).as_posix():sha(p) for p in dest.iterdir() if p.is_file()})
    write('DATA_LOCK.json',summary);log('data_frozen',**{k:summary[k] for k in ('admissions','patients','deaths','excluded_admissions')})

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['build','freeze']);a=p.parse_args()
    (HERE/'prepared').mkdir(exist_ok=True)
    c=candidates()
    if a.phase=='build':
        write('STATUS.json',dict(status='PREPROCESSING',model_inference_started=False))
        with ThreadPoolExecutor(max_workers=2) as pool:
            future=pool.submit(labs,c)
            ecg(c);cxr(c);future.result()
        freeze(c)
    else: freeze(c)
    write('STATUS.json',dict(status='DATA_FROZEN',model_inference_started=False))

if __name__=='__main__':
    try: main()
    except Exception as exc:
        write('STATUS.json',dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc()));raise
