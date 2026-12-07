"""Frozen inference only. Actual legacy constructors and inference are reused."""
from common import *
import argparse, traceback
import runtime
runtime()  # Legacy module sets cache paths at import; keep new runtime writes here.
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from encoders import SourceEncoder,sources_for,DIMS
from final_test_evaluation import _infer,select_rate_logits,FULL,ZERO,SOURCE_MODALITIES
from baselines_models import ZeroFillAdapter
from trainer import state_digest

class RawDataset(Dataset):
    def __init__(self,modality): self.a=np.load(HERE/f'data/{modality}.npy',mmap_mode='r')
    def __len__(self): return len(self.a)
    def __getitem__(self,i): return i,torch.from_numpy(np.array(self.a[i],copy=True))

class Features(Dataset):
    def __init__(self,seed):
        self.a={m:np.load(HERE/f'features/{seed}/{m}.npy',mmap_mode='r') for m in ('cxr','ecg','labs')}
    def __len__(self): return len(self.a['cxr'])
    def __getitem__(self,i): return dict(row=i,**{m:torch.from_numpy(np.array(x[i],copy=True)) for m,x in self.a.items()})

def bind():
    data=read(HERE/'DATA_LOCK.json')
    for path,digest in data['source_files'].items(): assert sha(path)==digest,path
    for path,digest in data['data_files'].items(): assert sha(HERE/path)==digest,path
    original=MAIN/'FINAL_MAINLINE_RETRAIN_V2_LOCK.json'
    assert sha(original)==original.with_suffix('.sha256').read_text().split()[0]
    lock=read(original)
    assert len(lock['runs'])==70
    bindings={}
    for run in lock['runs']:
        path=MAIN/run['checkpoint'];assert sha(path)==run['checkpoint_sha256'],str(path)
        bindings[run['run_id']]=dict(checkpoint=str(path),sha256=run['checkpoint_sha256'],config=run['config'])
    sources={}
    for seed in SEEDS:
        sources[str(seed)]=sources_for('C2',seed)
        for source in sources[str(seed)].values():
            assert sha(BASE/source['checkpoint'])==source['checkpoint_sha256']
    code=[Path(__file__),MAIN/'src/encoders.py',MAIN/'src/final_test_evaluation.py',MAIN/'src/trainer.py',
          MAIN/'src/u13_trainer.py',MAIN/'src/masked_transformer.py',MAIN/'src/u13_models.py',
          MAIN/'src/u14/statistics.py',MAIN/'src/evaluator.py']
    value=dict(status='FROZEN_BEFORE_INFERENCE',data_lock_sha256=sha(HERE/'DATA_LOCK.json'),
               original_model_lock_sha256=sha(original),bindings=bindings,sources=sources,
               inference_code={str(p):sha(p) for p in code},seeds=SEEDS,threshold=.5,calibration=False,
               training=False,model_selection=False,source_encoders='C2/E0/Labs',expected_metric_tasks=510)
    target=HERE/'MODEL_LOCK.json'
    if target.exists(): assert read(target)==value,'Changed inference binding; no implicit overwrite'
    else: write(target,value)
    return value

def features(seed,lock,n):
    folder=HERE/f'features/{seed}';folder.mkdir(parents=True,exist_ok=True)
    for m in ('cxr','ecg','labs'):
        manifest=folder/f'{m}_manifest.json'
        if manifest.exists():
            prior=read(manifest)
            assert prior['model_lock_sha256']==sha(HERE/'MODEL_LOCK.json')
            for p,digest in prior['files'].items(): assert sha(folder/p)==digest
            continue
        runtime.seed_all(seed)
        encoder=SourceEncoder(lock['sources'][str(seed)][m],m).cuda().eval().requires_grad_(False)
        before=encoder.scoped_digest()
        ds=RawDataset(m);assert len(ds)==n
        result=np.empty((n,DIMS[m]),dtype=np.float32);logits=np.empty(n,dtype=np.float32);seen=[]
        with torch.no_grad():
            for rows,values in DataLoader(ds,batch_size=16,shuffle=False,num_workers=0):
                values=values.cuda();z=encoder(values);p=encoder.output_head(z).flatten()
                indices=rows.numpy();result[indices]=z.cpu().numpy();logits[indices]=p.cpu().numpy();seen.extend(indices.tolist())
        assert seen==list(range(n)) and np.isfinite(result).all() and np.isfinite(logits).all()
        assert encoder.scoped_digest()==before
        np.save(folder/f'{m}.npy',result,allow_pickle=False);np.save(folder/f'{m}_source_logits.npy',logits,allow_pickle=False)
        write(manifest,dict(status='COMPLETE',model_lock_sha256=sha(HERE/'MODEL_LOCK.json'),rows=n,source_checkpoint_sha256=lock['sources'][str(seed)][m]['checkpoint_sha256'],
              files={p.name:sha(p) for p in (folder/f'{m}.npy',folder/f'{m}_source_logits.npy')}))
        del ds,encoder,result,logits
        torch.cuda.empty_cache();log('features_complete',seed=seed,modality=m,rows=n)

def load_model(binding):
    cfg=binding['config']
    assert sha(binding['checkpoint'])==binding['sha256']
    if cfg['stage']==13:
        from baselines_trainer import make_model
    else:
        from trainer import make_model
    model=make_model(cfg)
    state=torch.load(binding['checkpoint'],map_location='cpu',weights_only=False)
    assert state['config']==cfg
    model.load_state_dict(state['model'],strict=True)
    return model.eval().requires_grad_(False)

def save_predictions(method,seed,logs,bindings,rate_masks):
    folder=HERE/f'predictions/{seed}/{method}';folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'logits.npz'
    payload={'combination_'+code:values for code,values in logs.items()}
    if set(logs)==set(COMBINATIONS):
        for rate,mask in rate_masks.items():
            codes=np.array([''.join(str(int(v)) for v in row) for row in mask])
            payload[rate]=select_rate_logits(logs,codes)
    assert all(np.isfinite(v).all() for v in payload.values())
    np.savez(dest,**payload)
    write(folder/'manifest.json',dict(status='COMPLETE',model_lock_sha256=sha(HERE/'MODEL_LOCK.json'),
          method=method,seed=seed,bindings=bindings,tasks=list(payload),file_sha256=sha(dest)))
    log('predictions_complete',seed=seed,method=method,tasks=len(payload))

def exists(method,seed):
    folder=HERE/f'predictions/{seed}/{method}'
    if not (folder/'manifest.json').exists(): return False
    m=read(folder/'manifest.json')
    assert m['model_lock_sha256']==sha(HERE/'MODEL_LOCK.json') and sha(folder/'logits.npz')==m['file_sha256']
    return True

def inference(seed,lock,c,rate_masks):
    ds=Features(seed);assert len(ds)==len(c)
    masks={code:np.tile(np.array(list(code),dtype='int8').astype(bool),(len(c),1)) for code in COMBINATIONS}
    configs={v['config']['candidate_id']:v for v in lock['bindings'].values() if v['config']['seed']==seed}
    for method in FULL:
        if exists(method,seed) and exists(ZERO[method],seed): continue
        binding=configs[method];model=load_model(binding);before=state_digest(model)
        if not exists(method,seed):
            save_predictions(method,seed,_infer(model,ds,{'111':masks['111']}),{'111':binding['sha256']},rate_masks)
        if not exists(ZERO[method],seed):
            save_predictions(ZERO[method],seed,_infer(ZeroFillAdapter(model.fusion).eval().requires_grad_(False),ds,masks),
                             {code:binding['sha256'] for code in COMBINATIONS},rate_masks)
        assert state_digest(model)==before
        del model;torch.cuda.empty_cache()
    for method in ('proposed','proposed_no_consistency','medfuse_style','drfuse_style'):
        if exists(method,seed): continue
        binding=configs[method];model=load_model(binding);before=state_digest(model)
        save_predictions(method,seed,_infer(model,ds,masks),{code:binding['sha256'] for code in COMBINATIONS},rate_masks)
        assert state_digest(model)==before
        del model;torch.cuda.empty_cache()
    if not exists('combination_specific',seed):
        logs={};bindings={}
        for code in COMBINATIONS:
            binding=configs['combination_'+code];model=load_model(binding);before=state_digest(model)
            logs.update(_infer(model,ds,{code:masks[code]}));bindings[code]=binding['sha256']
            assert state_digest(model)==before
            del model;torch.cuda.empty_cache()
        save_predictions('combination_specific',seed,logs,bindings,rate_masks)
    for role,(modality,code) in SOURCE_MODALITIES.items():
        if exists(role,seed): continue
        source=lock['sources'][str(seed)][modality]
        save_predictions(role,seed,{code:np.load(HERE/f'features/{seed}/{modality}_source_logits.npy')},
                         {code:source['checkpoint_sha256']},rate_masks)
    log('seed_inference_complete',seed=seed)

def main():
    assert torch.cuda.is_available()
    lock=bind();c=pd.read_parquet(HERE/'data/cohort.parquet')
    with np.load(HERE/'data/masks.npz') as z:
        assert np.array_equal(z['sample_id_hash'],c.sample_id_hash)
        rate_masks={key:np.array(z[key],copy=True) for key in z.files if key.startswith('rate_')}
    write('STATUS.json',dict(status='FROZEN_MODEL_INFERENCE',rows=len(c),training=False))
    for seed in SEEDS:
        features(seed,lock,len(c));inference(seed,lock,c,rate_masks)
    entries=[]
    for folder in sorted((HERE/'predictions').glob('*/*')):
        m=read(folder/'manifest.json')
        for task in m['tasks']: entries.append(dict(method=m['method'],seed=m['seed'],condition=task,file=(folder/'logits.npz').relative_to(HERE).as_posix()))
    assert len(entries)==510 and len({(e['method'],e['seed'],e['condition']) for e in entries})==510
    pd.DataFrame(entries).to_csv(HERE/'prediction_index.csv',index=False)
    write('INFERENCE_COMPLETE.json',dict(status='COMPLETE',tasks=510,seeds=SEEDS,model_lock_sha256=sha(HERE/'MODEL_LOCK.json'),
          prediction_files={str(p.relative_to(HERE)):sha(p) for p in (HERE/'predictions').rglob('logits.npz')},
          parameters_updated=False,threshold_changed=False,scalers_refitted=False))
    write('STATUS.json',dict(status='INFERENCE_COMPLETE_STATISTICS_PENDING',tasks=510))
    log('all_inference_complete',tasks=510)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        write('STATUS.json',dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc()));raise
