"""Step40 CXR-only loader audit. Does not implement U08 multimodal Dataset."""
import json,random,time,traceback
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from src.data.cxr_reader import ROOT,OUT,SEED,CXRReader,imagenet_constants,digest
from src.data.cxr_val_transform import CXRValTransform
from src.data.cxr_train_transform import CXRTrainTransform

def worker_init(worker_id):
    seed=torch.initial_seed()%2**32
    random.seed(seed);np.random.seed(seed);torch.set_num_threads(1)

class CXRDataset(Dataset):
    def __init__(self,split,augment=None):
        if split not in ['train','validation','test']:raise ValueError('Invalid split')
        self.split=split;self.augment=(split=='train') if augment is None else bool(augment)
        if self.augment and split!='train':raise ValueError('Augmentation forbidden for validation/test')
        index=pd.read_csv(OUT/'cxr_processed_index.csv')
        self.rows=index[index.split==split].to_dict('records')
        self.maps={};self.transform=CXRTrainTransform() if self.augment else None
        self.mean,self.std=[np.asarray(a,dtype=np.float32)[:,None,None] for a in imagenet_constants()]
    def __len__(self):return len(self.rows)
    def _array(self,path):
        if path not in self.maps:self.maps[path]=np.load(ROOT/path,mmap_mode='r',allow_pickle=False)
        return self.maps[path]
    def __getstate__(self):
        state=self.__dict__.copy();state['maps']={};return state
    def __getitem__(self,i):
        r=self.rows[i]
        if self.augment:
            x=np.array(self._array(r['npy_path'])[r['npy_row']],dtype=np.float32,copy=True)
            x=x*self.std+self.mean
            if not np.isfinite(x).all() or x.min() < -2e-6 or x.max()>1+2e-6:raise ValueError('Invalid source pixels')
            out=self.transform(x.clip(0,1))
        else:
            x=np.array(self._array(r['processed_path'])[r['processed_row']],dtype=np.float32,copy=True)
            out=torch.from_numpy(x)
        if out.shape!=(3,224,224) or not torch.isfinite(out).all():raise ValueError('CXR decode/shape/numeric failure')
        return {'cxr':out,'sample_id':r['sample_id'],'split':self.split,
            'label':int(r['hospital_expire_flag']),'augmented':self.augment}

def main():
    assert json.loads((OUT/'step39_acceptance.json').read_text())['status']=='PASS'
    torch.set_num_threads(4);torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    log=(OUT/'cxr_loader_audit.log').open('w',encoding='utf-8')
    def emit(msg):print(msg,flush=True);log.write(str(msg)+'\n');log.flush()
    try:
        reader=CXRReader();cohort=reader.cohort;truth=cohort.set_index('sample_id').hospital_expire_flag.to_dict()
        expected=cohort.groupby('split').size().to_dict()
        # Validate that held-out cache matches fresh deterministic processing; never augmented.
        index=pd.read_csv(OUT/'cxr_processed_index.csv');arr=np.load(OUT/'cxr_224.npy',mmap_mode='r')
        val_tf=CXRValTransform()
        eligible=np.flatnonzero(cohort.split.to_numpy()!='train')
        for i in np.random.default_rng(SEED).choice(eligible,100,replace=False):
            assert np.array_equal(val_tf(reader.read(i,True)).numpy(),arr[int(index.iloc[i].processed_row)])
        emit('Heldout cache vs fresh deterministic transform: 100/100 bitwise equal')
        summary=[];all_seen=set()
        for split in ['train','validation','test']:
            ds=CXRDataset(split)
            loader=DataLoader(ds,batch_size=16,shuffle=(split=='train'),num_workers=2,
                worker_init_fn=worker_init,generator=torch.Generator().manual_seed(SEED),
                drop_last=False,pin_memory=False,prefetch_factor=2)
            start=time.perf_counter();count=0;seen=set();batch_count=0;lo=np.inf;hi=-np.inf
            for batch in loader:
                x=batch['cxr'];n=len(x)
                assert x.shape==(n,3,224,224) and x.dtype==torch.float32 and torch.isfinite(x).all()
                assert float(x.min())>=-2.11801 and float(x.max())<=2.64001
                assert all(s==split for s in batch['split'])
                assert batch['augmented'].all().item() if split=='train' else not batch['augmented'].any().item()
                for sid,y in zip(batch['sample_id'],batch['label'].tolist()):
                    assert sid not in seen and sid not in all_seen and truth[sid]==y
                    seen.add(sid)
                lo=min(lo,float(x.min()));hi=max(hi,float(x.max()));count+=n;batch_count+=1
                if batch_count%100==0:emit(f'{split}: {count}/{len(ds)} read')
            elapsed=time.perf_counter()-start
            assert count==expected[split] and seen==set(cohort.loc[cohort.split==split,'sample_id'])
            all_seen|=seen
            result=dict(split=split,rows=count,batches=batch_count,batch_size=16,workers=2,
                seconds=elapsed,samples_per_sec=count/elapsed,normalized_min=lo,normalized_max=hi,
                read_errors=0,nan_inf=0,shape_drift=0,label_alignment_errors=0,duplicates=0,
                augmented=(split=='train'),model_updates=0,status='PASS')
            summary.append(result);emit(json.dumps(result))
        assert len(all_seen)==len(cohort)
        final=dict(step=40,status='PASS',rows=len(all_seen),splits=summary,model_updates=0,
            heldout_cache_equal_samples=100,cohort_sha256=digest(ROOT/'02_cohort/cohort_index_v1.parquet'))
        (OUT/'step40_acceptance.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
        # Archive the exact U05 code/config/input-index hashes, not a new study step.
        names=['cxr_source_mapping.csv','cxr_quality_flags.csv','resolution_benchmark.csv',
            'cxr_processed_index.csv','cxr_statistics.json','cxr_224.sha256']
        sources=['cxr_reader.py','audit_cxr_quality.py','finalize_cxr_quality.py','benchmark_cxr_resolution.py',
            'cxr_val_transform.py','cxr_train_transform.py','finalize_cxr_augmentation.py',
            'build_cxr_processed_index.py','cxr_statistics.py','audit_cxr_loader.py']
        gates={str(i):json.loads((OUT/f'step{i}_acceptance.json').read_text())['status'] for i in range(33,41)}
        assert all(v.startswith('PASS') for v in gates.values())
        manifest=dict(unit='U05',status='PASS_WITH_DOCUMENTED_SOURCE_LIMITATIONS',steps=gates,
            cohort_sha256=final['cohort_sha256'],artifacts={n:digest(OUT/n) for n in names},
            code_sha256={n:digest(ROOT/'src/data'/n) for n in sources},
            limitations=['Official NPY replaces JPG by user authorization; prior crop cannot be undone',
            '339 wide-edge flags retained; visual crop/contrast limitations recorded',
            'Orientation absolute left/right not certified; 72-image gross-orientation review only',
            'Resolution performance is a frozen-feature pilot, not U09 full fine-tuning'])
        (OUT/'u05_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        emit('STEP40 PASS; U05 completed; no model updates')
    except Exception:
        emit(traceback.format_exc());raise
    finally:log.close()

if __name__=='__main__':main()
