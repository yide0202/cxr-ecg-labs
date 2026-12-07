"""Topic_02_02 steps45-48. Official sklearn normalization, SciPy optional filters, PyTorch loader."""
from pathlib import Path
import sys, argparse, json, time, inspect, hashlib, shutil
import numpy as np
import pandas as pd
import scipy, sklearn, torch, yaml, psutil
from scipy.signal import butter, sosfiltfilt
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ecg_reader import ECGReader,ROOT,COHORT_HASH,SEED,digest,save_json,save_csv
from ecg_batch_read import ordered_prefetch
from ecg_preprocessing import OUT,ORDER,reorder,fixed_length,require_previous,begin as begin_base,finish,update_status
VERSION='ecg_wfdb_v1_quality_r1_train_zscore'

def begin(step):
    run=begin_base(step)
    run['pipeline_source_sha256']=digest(Path(__file__))
    return run

def ids_hash(ids):
    return hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest()

def raw_values(reader,i):
    r=reader.read(int(i))
    x,_,_=fixed_length(reorder(r),r.fs)
    if not np.isfinite(x).all() or np.any(np.all(x==0,axis=1)):
        raise ValueError('Unresolved hard ECG quality failure')
    return x

def load_scaler():
    config=json.loads((OUT/'ecg_normalization.json').read_text())
    assert config['cohort_sha256']==COHORT_HASH and config['lead_order']==ORDER
    s=StandardScaler()
    s.mean_=np.asarray(config['mean_mV'],dtype=np.float64)
    s.var_=np.asarray(config['variance_mV2'],dtype=np.float64)
    s.scale_=np.asarray(config['std_mV'],dtype=np.float64)
    s.n_features_in_=12; s.n_samples_seen_=np.int64(config['timepoints_per_lead'])
    return s

def normalize(x,scaler):
    if x.shape!=(12,5000) or not np.isfinite(x).all(): raise ValueError('Invalid normalization input')
    return np.ascontiguousarray(scaler.transform(x.T.astype(np.float64)).T,dtype=np.float32)

def step45():
    previous=require_previous(44)
    assert previous['advance_to_step45_allowed']
    run=begin(45); reader=ECGReader(); scaler=StandardScaler(); used=[]
    train=np.flatnonzero(reader.cohort.split.eq('train').to_numpy())
    sums=np.zeros(12); sums2=np.zeros(12); points=0
    for j,(i,raw) in enumerate(ordered_prefetch(lambda i:raw_values(reader,i),train)):
        x=raw.astype(np.float64)
        scaler.partial_fit(x.T)
        sums+=x.sum(axis=1); sums2+=(x*x).sum(axis=1); points+=5000
        used.append(reader.rows[i]['sample_id'])
        if (j+1)%1000==0: print(f'STEP45 train={j+1}/{len(train)}',flush=True)
    held=set(reader.cohort.loc[reader.cohort.split.ne('train'),'sample_id'])
    assert not set(used)&held and used==reader.cohort.loc[reader.cohort.split.eq('train'),'sample_id'].tolist()
    assert scaler.n_samples_seen_==points and np.isfinite(scaler.scale_).all() and (scaler.var_>0).all()
    np.testing.assert_allclose(scaler.mean_,sums/points,atol=1e-12,rtol=1e-9)
    np.testing.assert_allclose(scaler.var_,sums2/points-(sums/points)**2,atol=1e-12,rtol=1e-9)
    config=dict(version=VERSION,method='training-only per-lead StandardScaler incremental population mean/std',
        lead_order=ORDER,cohort_sha256=COHORT_HASH,fit_split='train',fit_admissions=len(used),fit_sample_ids=used,
        fit_sample_ids_sha256=ids_hash(used),validation_test_fit_admissions=0,timepoints_per_lead=points,
        mean_mV=scaler.mean_.tolist(),variance_mV2=scaler.var_.tolist(),std_mV=scaler.scale_.tolist(),
        ddof=0,clipping=False,nan_imputation=False,input_filter='none',output_dtype='float32',
        sklearn_version=sklearn.__version__,official_source=f'https://github.com/scikit-learn/scikit-learn/blob/{sklearn.__version__}/sklearn/preprocessing/_data.py',
        implementation_sha256=digest(inspect.getfile(StandardScaler)),
        optional_filter_note='Optional filters run in physical mV before applying these fixed unfiltered-training statistics; main pipeline keeps all filters disabled.')
    save_json(OUT/'ecg_normalization.json',config)
    reloaded=load_scaler(); x=raw_values(reader,train[0])
    assert np.array_equal(normalize(x,scaler),normalize(x,reloaded))
    finish(run,['ecg_normalization.json'],status='PASS',fit_admissions=len(used),timepoints_per_lead=points,
        validation_test_fit_admissions=0,independent_moment_check=True,serialization_exact=True,lead_order=ORDER)
    update_status(45,quality_revision='v1_ecg_quality_r1')

def apply_filter(x,mode,config):
    if x.shape!=(12,5000) or not np.isfinite(x).all(): raise ValueError('Invalid filter input')
    if mode=='none': return x.copy()
    if mode=='bandpass':
        p=config['bandpass']; sos=butter(p['prototype_order'],p['cutoff_hz'],btype='bandpass',fs=config['sampling_rate_hz'],output='sos')
    elif mode=='baseline_highpass':
        p=config['baseline_highpass']; sos=butter(p['order'],p['cutoff_hz'],btype='highpass',fs=config['sampling_rate_hz'],output='sos')
    else: raise ValueError('Unknown filter mode')
    return sosfiltfilt(sos,x.astype(np.float64),axis=1,padtype=config['padtype'])

def step46():
    require_previous(45); run=begin(46)
    config=dict(version=VERSION,sampling_rate_hz=500,default_mode='none',
        bandpass=dict(enabled=False,cutoff_hz=[0.5,40.0],prototype_order=4,single_pass_effective_order=8,implementation='scipy.signal.butter + sosfiltfilt'),
        baseline_highpass=dict(enabled=False,cutoff_hz=0.5,order=2,implementation='scipy.signal.butter + sosfiltfilt'),
        filter_modes_mutually_exclusive=True,padtype='odd',padlen='SciPy default',phase='forward-backward zero phase',
        parameter_basis='Explicit engineering configuration for optional preprocessing; no outcome/performance tuning; not a clinical diagnostic bandwidth claim.',
        main_analysis='unfiltered physical signal then locked training-only per-lead normalization',
        scipy_version=scipy.__version__,official_sources=[f'https://github.com/scipy/scipy/blob/v{scipy.__version__}/scipy/signal/_filter_design.py',f'https://github.com/scipy/scipy/blob/v{scipy.__version__}/scipy/signal/_signaltools.py'],
        source_sha256={'butter':digest(inspect.getfile(butter)),'sosfiltfilt':digest(inspect.getfile(sosfiltfilt))})
    (OUT/'ecg_filter_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    reader=ECGReader(); ids=np.random.default_rng(SEED).choice(len(reader),100,replace=False)
    results=[]
    # Synthetic impulses check filter mechanics only, never counted as patient evidence.
    probe=np.zeros((12,5000),dtype=np.float64); probe[:,2500]=1
    for mode in ['none','bandpass','baseline_highpass']:
        for i in ids:
            x=raw_values(reader,i); a=apply_filter(x,mode,config); b=apply_filter(x,mode,config)
            assert a.shape==x.shape and np.isfinite(a).all() and np.array_equal(a,b)
            if mode=='none': assert np.array_equal(a,x)
        filtered=apply_filter(probe,mode,config)
        lag=int(np.argmax(np.abs(filtered[0]))-2500)
        assert lag==0
        results.append(dict(mode=mode,real_records_tested=100,shape_errors=0,nonfinite_errors=0,repeat_exact=True,impulse_peak_lag_samples=lag))
    finish(run,['ecg_filter_config.yaml'],status='PASS',default_mode='none',tests=results,
        phase_scope='Forward-backward filter and centered-impulse zero-lag check; does not certify clinical morphology or eliminate all boundary effects')
    update_status(46,quality_revision='v1_ecg_quality_r1')

def step47():
    require_previous(45); require_previous(46); run=begin(47); reader=ECGReader(); scaler=load_scaler()
    normalization_hash=digest(OUT/'ecg_normalization.json')
    final=OUT/'ecg_5000.npy'; partial=OUT/'ecg_5000.partial.npy'
    if final.exists() or partial.exists(): raise FileExistsError('Existing tensor cache requires investigation; no overwrite')
    if shutil.disk_usage(OUT).free-len(reader)*12*5000*4<30*1024**3: raise RuntimeError('Disk headroom below 30 GiB')
    array=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(reader),12,5000))
    q=pd.read_csv(OUT/'ecg_quality_flags.csv').set_index('sample_id')
    rows=[]
    for i,raw in ordered_prefetch(lambda i:raw_values(reader,i),range(len(reader))):
        r=reader.rows[i]
        x=normalize(raw,scaler)
        assert np.isfinite(x).all() and x.shape==(12,5000)
        array[i]=x; flags=q.loc[r['sample_id']]
        rows.append(dict(sample_id=r['sample_id'],subject_id=r['subject_id'],hadm_id=r['hadm_id'],split=r['split'],
            ecg_study_id=r['ecg_study_id'],ecg_time=str(r['ecg_time']),original_path=r['ecg_path'],
            source_path=str((OUT/'source_wfdb'/r['ecg_path']).relative_to(ROOT)).replace('\\','/'),
            processed_path=str(final.relative_to(ROOT)).replace('\\','/'),processed_row=i,shape='12x5000',dtype='float32',
            sampling_rate_hz=500,lead_order=json.dumps(ORDER),lead_quality=flags['lead_details'],
            screening_flags=json.dumps([k for k in ['near_constant','flatline','extreme_amplitude','suspected_saturation'] if flags[k]]),
            quality_pass=True,processing_decision=flags['processing_decision'],processing_version=VERSION,cohort_sha256=COHORT_HASH,
            normalization_path='03_processed/ecg/v1/ecg_normalization.json',normalization_sha256=normalization_hash,
            filter_mode='none',augmentation=False,hospital_expire_flag=r['hospital_expire_flag']))
        if (i+1)%1000==0: print(f'STEP47 processed={i+1}/{len(reader)}',flush=True)
    assert digest(OUT/'ecg_normalization.json')==normalization_hash
    array.flush(); del array; partial.rename(final)
    index=pd.DataFrame(rows); assert index.sample_id.tolist()==reader.cohort.sample_id.tolist()
    assert index.processed_row.is_unique and index.sample_id.is_unique
    save_csv(OUT/'ecg_processed_index.csv',index)
    h=digest(final); (OUT/'ecg_5000.sha256').write_text(h+'  ecg_5000.npy\n',encoding='ascii')
    finish(run,['ecg_processed_index.csv','ecg_5000.sha256'],status='PASS',rows=len(index),one_to_one=True,
        tensor_sha256=h,shape=[len(index),12,5000],split_counts=index.groupby('split').size().to_dict(),default_filter='none')
    update_status(47,quality_revision='v1_ecg_quality_r1')

class ECGDataset(Dataset):
    def __init__(self,split):
        if split not in ('train','validation','test'): raise ValueError('Unknown split')
        idx=pd.read_csv(OUT/'ecg_processed_index.csv'); self.rows=idx[idx.split.eq(split)].to_dict('records'); self.cache=None
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        if self.cache is None: self.cache=np.load(ROOT/r['processed_path'],mmap_mode='r',allow_pickle=False)
        x=np.array(self.cache[int(r['processed_row'])],copy=True)
        if x.shape!=(12,5000) or not np.isfinite(x).all(): raise ValueError('Loader shape or numeric error')
        return {'ecg':torch.from_numpy(x),'sample_id':r['sample_id'],'cohort_row':int(r['processed_row']),'split':r['split']}

def step48():
    require_previous(47); run=begin(48); torch.set_num_threads(4)
    reader=ECGReader(); scaler=load_scaler()
    assert digest(OUT/'ecg_5000.npy')==(OUT/'ecg_5000.sha256').read_text().split()[0]
    idx=pd.read_csv(OUT/'ecg_processed_index.csv')
    assert idx.sample_id.tolist()==reader.cohort.sample_id.tolist()
    assert idx.cohort_sha256.eq(COHORT_HASH).all()
    assert idx.lead_order.eq(json.dumps(ORDER)).all()
    stats=[]; seen=set(); process=psutil.Process(); peak=process.memory_info().rss
    with (OUT/'ecg_loader_audit.log').open('w',encoding='utf-8') as log:
        def emit(msg): print(msg,flush=True); log.write(str(msg)+'\n'); log.flush()
        for split in ('train','validation','test'):
            ds=ECGDataset(split); loader=DataLoader(ds,batch_size=32,shuffle=split=='train',num_workers=0,drop_last=False,generator=torch.Generator().manual_seed(SEED))
            start=time.perf_counter(); n=0; lo=float('inf'); hi=-float('inf'); raw_lo=float('inf'); raw_hi=-float('inf'); batches=0
            for batch in loader:
                x=batch['ecg']; assert tuple(x.shape[1:])==(12,5000) and x.dtype==torch.float32 and torch.isfinite(x).all()
                for j,(i,raw) in enumerate(ordered_prefetch(lambda i:raw_values(reader,i),batch['cohort_row'].tolist())):
                    sid=batch['sample_id'][j]
                    assert sid not in seen and reader.rows[i]['sample_id']==sid and reader.rows[i]['split']==split
                    # Every cached signal must exactly reproduce official source decoding, lead reorder and locked scaling.
                    expected=normalize(raw,scaler)
                    assert np.array_equal(x[j].numpy(),expected), 'Cached waveform or lead mapping drift'
                    raw_lo=min(raw_lo,float(raw.min())); raw_hi=max(raw_hi,float(raw.max())); seen.add(sid)
                lo=min(lo,float(x.min())); hi=max(hi,float(x.max())); n+=len(x); batches+=1
                peak=max(peak,process.memory_info().rss)
                if batches%50==0: emit(f'STEP48 {split} {n}/{len(ds)}')
            seconds=time.perf_counter()-start
            assert n==len(ds)==int(reader.cohort.split.eq(split).sum())
            record=dict(split=split,rows=n,batches=batches,seconds=seconds,samples_per_second=n/seconds,
                normalized_min=lo,normalized_max=hi,raw_min_mV=raw_lo,raw_max_mV=raw_hi,
                read_errors=0,nan_inf=0,shape_drift=0,lead_misalignment=0,source_cache_mismatch=0,
                batch_size=32,num_workers=0,source_verification_threads=4,filter_mode='none',augmentation=False,model_updates=0)
            stats.append(record); emit(json.dumps(record))
        assert len(seen)==len(reader)
        peak=max(peak,getattr(process.memory_info(),'peak_wset',peak))
        result=dict(status='PASS',rows=len(seen),splits=stats,peak_process_rss_MiB=peak/1024**2,
            memory_measurement='Windows process peak working set when available, otherwise maximum batch-sampled RSS',
            throughput_scope='DataLoader plus per-record original WFDB decoding and exact cache/lead comparison',
            every_record_source_comparison=True,read_errors=0,nan_inf=0,lead_misalignment=0,model_updates=0)
        emit(json.dumps(result))
    finish(run,['ecg_loader_audit.log'],**result)
    update_status(48,status='U06_COMPLETE_WITH_DOCUMENTED_QUALITY_REVISION',quality_revision='v1_ecg_quality_r1',
        all_steps_acceptance_passed=True,original_archive_modified=False,old_cohort_preserved=True,
        frozen_cohort_modified=True,nan_imputation_performed=False,signal_repair_performed=False,
        final_rows=len(reader),completion_word_report_created=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--step',type=int,choices=[45,46,47,48],required=True)
    a=p.parse_args(); {45:step45,46:step46,47:step47,48:step48}[a.step]()
