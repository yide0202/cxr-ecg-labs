"""Execute U10/75 only after the matched-cohort G5 release exists."""
import argparse, gc, json, time
from pathlib import Path
import torch
from src.data.features_checks import ROOT, digest
from src.data.dataloader_factory_temporal import make_dataloader
from src.models.complete_baselines import CompleteBaseline
from src.models.projection_heads import MODALITIES
from src.training.trainer import move_batch, write_json
from src.training.complete_locked import initialize, PLAN, AUDIT, config_for, read_plan
from src.utils.seed import seed_everything

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--initialize',action='store_true')
    args=parser.parse_args()
    plan=initialize() if args.initialize else read_plan()
    target=AUDIT/'step75_acceptance.json'
    if target.exists(): raise FileExistsError('Step75 evidence already exists')
    config=config_for(plan,'complete_concat','frozen',1)
    torch.set_num_threads(4); seed_everything(config['seed'])
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    model=CompleteBaseline(config,plan['encoder_sources']['seed01']).cuda().eval()
    loader=make_dataloader('train',batch_size=config['batch_size'],num_workers=0,
        modalities=list(MODALITIES),seed=config['seed'],augment=False,drop_last=False)
    batch=move_batch(next(iter(loader)),'cuda')
    torch.cuda.reset_peak_memory_stats()
    # Real-input embedding/gradient mechanics only; no optimizer step, prediction
    # performance, label-derived selection, or new training run is claimed here.
    features=model.raw_features(batch); tokens=model.projections(features)
    sum(t.square().mean() for t in tokens.values()).backward()
    finite=all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if not finite: raise FloatingPointError('Step75 projection/encoder gradient test failed')
    shapes={m:list(tokens[m].shape) for m in MODALITIES}
    if set(tuple(shape) for shape in shapes.values())!={(config['batch_size'],128)}:
        raise ValueError('Three token shapes are not B x 128')
    result={'status':'PASS','step':75,'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'cohort_sha256':plan['cohort_sha256'],'plan_sha256':digest(PLAN),
        'raw_shapes':{m:list(features[m].shape) for m in MODALITIES},'projected_shapes':shapes,
        'dtype':'float32','real_training_batch_size':len(batch['label']),'optimizer_updates':0,
        'finite_projection_backward':True,'test_access':False,
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(),
        'projection_heads_sha256':digest(ROOT/'src/models/projection_heads.py'),
        'evaluation_kind':'real-input shape/gradient mechanics, not a performance result'}
    write_json(target,result); print(json.dumps(result),flush=True)
    del model,features,tokens,batch;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__': main()
