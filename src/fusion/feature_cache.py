"""Fresh formal frozen embeddings. No source model ranking or development cache reuse."""
from runtime import *
import numpy as np,pandas as pd,torch
from encoders import SourceEncoder,DIMS
from evaluator import metrics
from scipy.special import expit

def feature_paths(cxr,seed,split):
    split_check(split);label=f'seed{SEEDS.index(seed)+1:02}'
    roles=dict(cxr=cxr,ecg='E0',labs='Labs')
    return {m:f'03_processed/features/{label}/{role}/{split}.npy' for m,role in roles.items()}

def build_features():
    from cache_integrity import raw_cache,feature_file
    registry=read(ROOT/'01_inventory/input_registry.json')
    for split in ['train','validation']:raw_cache(split)
    for label,sources in registry['sources'].items():
        for role,source in sources.items():
            folder=output(f'03_processed/features/{label}/{role}')
            if (folder/'manifest.json').exists():
                for split,item in read(folder/'manifest.json')['splits'].items():
                    feature_file(item['path'],split,'cxr' if role.startswith('C') else 'ecg' if role=='E0' else 'labs')
                continue
            folder.mkdir(parents=True,exist_ok=True)
            modality='cxr' if role.startswith('C') else 'ecg' if role=='E0' else 'labs'
            seed_all(source['seed']);model=SourceEncoder(source,modality).cuda().eval()
            initial=model.scoped_digest();result={}
            splits=['validation'] if role=='C0' else ['train','validation']
            for split in splits:
                split_check(split)
                c=pd.read_parquet(output(f'03_processed/{split}/cohort.parquet'))
                raw=np.load(output(f'03_processed/{split}/{modality}.npy'),mmap_mode='r',allow_pickle=False)
                out=np.empty((len(c),DIMS[modality]),dtype=np.float32);logits=np.empty(len(c),dtype=np.float32)
                with torch.no_grad():
                    for start in range(0,len(c),16):
                        x=torch.from_numpy(np.array(raw[start:start+16],copy=True)).cuda()
                        z=model(x);p=model.output_head(z).flatten()
                        check(torch.isfinite(p).all().item(),'Source classifier nonfinite')
                        out[start:start+len(x)]=z.cpu().numpy();logits[start:start+len(x)]=p.cpu().numpy()
                check(model.scoped_digest()==initial,'Frozen source encoder changed during caching')
                path=folder/(split+'.npy');np.save(output(path),out,allow_pickle=False)
                result[split]=dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path),shape=list(out.shape),
                    cohort_sha256=sha(output(f'03_processed/{split}/cohort.parquet')))
            json_write(folder/'manifest.json',dict(source=source,feature_dim=DIMS[modality],
                encoder_state_unchanged=True,encoder_state_sha256=initial,splits=result,test_access=False,
                validation_artifacts={},generation='fresh_formal_source_encoder_forward',
                source_checkpoint_sha256=source['checkpoint_sha256'],development_cache_reused=False),exclusive=True)
            print('FEATURE_COMPLETE',label,role,flush=True)
            del model;torch.cuda.empty_cache()
    verify_protected()
