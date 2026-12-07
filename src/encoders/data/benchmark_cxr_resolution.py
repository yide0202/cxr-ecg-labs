"""Step35. Torchvision ResNet50 frozen-feature pilot, NOT U09 final training.
Model code is imported unchanged from official torchvision.
Head-only SGD/StepLR follows the official PyTorch transfer learning tutorial.
Binary BCE head and fixed cropped-NPY input adapt it to this project.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json, time, random, sys, inspect, copy
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torchvision
from torchvision import transforms as T
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from src.data.cxr_reader import ROOT,OUT,SEED,CXRReader,imagenet_constants,digest

def transform(size):
    mean,std=imagenet_constants()
    return T.Compose([T.Resize(size,interpolation=T.InterpolationMode.BILINEAR,antialias=True),
        T.CenterCrop(size),T.Normalize(mean,std)])

def batches(reader,indices,size,batch_size=16):
    tf=transform(size)
    for start in range(0,len(indices),batch_size):
        rows=indices[start:start+batch_size]
        yield tf(torch.from_numpy(np.stack([reader.read(i,True) for i in rows]))).cuda(), rows

def main():
    assert json.loads((OUT/'step34_acceptance.json').read_text())['status'].startswith('PASS')
    torch.set_num_threads(4); torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    torch.cuda.manual_seed_all(SEED); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    if not torch.cuda.is_available(): raise RuntimeError('GPU required for actual memory measurement')
    run=ROOT/'06_runs'/('u05_resolution_seed20260904_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    run.mkdir(parents=True,exist_ok=False)
    torch.hub.set_dir(str(ROOT/'06_runs/official_weights'))
    config=dict(seed=SEED,resolutions=[224,320],backbone='torchvision.models.resnet50',
        weights='IMAGENET1K_V1',training='frozen backbone + binary linear head; not full fine-tuning',
        epochs=25,batch_size=16,head_batch_size=64,optimizer='SGD',lr=0.001,momentum=0.9,
        scheduler='StepLR(step_size=7,gamma=0.1)',loss='BCEWithLogitsLoss',test_used=False,
        input='Inverse ImageNet NPY; Resize(short edge=size); CenterCrop(size); Normalize(ImageNet)',
        model_source='https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py',
        recipe_source='https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html',
        adaptation='ResNet50 allowed by Topic; precompute fixed features; binary head; validation AUPRC selection',
        main_resolution=224,resource_budget={'batch_size':16,'workers':2,'max_gpu_allocated_mib':8192,
        'min_disk_free_gib':30,'precision':'float32','concurrent_gpu_jobs':1})
    (run/'config.yaml').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (run/'environment.txt').write_text(f'python={sys.version}\ntorch={torch.__version__}\ntorchvision={torchvision.__version__}\ngpu={torch.cuda.get_device_name()}\n',encoding='utf-8')
    log=(run/'train.log').open('w',encoding='utf-8')
    def emit(x): print(x,flush=True); log.write(str(x)+'\n'); log.flush()
    reader=CXRReader(); c=reader.cohort
    train_ids=list(np.flatnonzero(c.split.to_numpy()=='train'))
    val_ids=list(np.flatnonzero(c.split.to_numpy()=='validation'))
    indices=train_ids+val_ids
    model=resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).cuda().eval()
    model.fc=torch.nn.Identity()
    for p in model.parameters(): p.requires_grad_(False)
    metrics=[]; all_predictions=[]; ckpts={}
    for size in [224,320]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        x,_=next(batches(reader,train_ids[:16],size))
        with torch.inference_mode():
            for _ in range(5): model(x)
            torch.cuda.synchronize(); start=time.perf_counter()
            for _ in range(20): model(x)
            torch.cuda.synchronize()
        speed=16*20/(time.perf_counter()-start)
        infer_memory=torch.cuda.max_memory_allocated()/1024**2
        # Measure a real full-backprop batch without optimizer update.
        for p in model.parameters(): p.requires_grad_(True)
        probe=torch.nn.Linear(2048,1).cuda()
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t=time.perf_counter()
        z=probe(model(x)).flatten(); loss=torch.nn.functional.binary_cross_entropy_with_logits(z,torch.zeros_like(z))
        loss.backward(); torch.cuda.synchronize()
        back_time=time.perf_counter()-t; train_memory=torch.cuda.max_memory_allocated()/1024**2
        model.zero_grad(set_to_none=True)
        for p in model.parameters(): p.requires_grad_(False)
        del x,z,loss,probe
        if train_memory>8192: raise RuntimeError('GPU resource budget exceeded')
        features=[]; start=time.perf_counter()
        with torch.inference_mode():
            for bi,(x,_) in enumerate(batches(reader,indices,size)):
                features.append(model(x).float().cpu())
                if (bi+1)%80==0: emit(f'resolution={size} feature batches={bi+1}/370')
        torch.cuda.synchronize(); feature_seconds=time.perf_counter()-start
        f=torch.cat(features); assert torch.isfinite(f).all()
        xtr=f[:len(train_ids)].cuda(); xv=f[len(train_ids):].cuda()
        ytr=torch.tensor(c.iloc[train_ids].hospital_expire_flag.to_numpy(),dtype=torch.float32,device='cuda')
        yv=c.iloc[val_ids].hospital_expire_flag.to_numpy()
        torch.manual_seed(SEED); head=torch.nn.Linear(2048,1).cuda()
        opt=torch.optim.SGD(head.parameters(),lr=.001,momentum=.9)
        sched=torch.optim.lr_scheduler.StepLR(opt,step_size=7,gamma=.1)
        best=-1; best_epoch=0; best_state=None
        for epoch in range(25):
            order=torch.randperm(len(xtr),generator=torch.Generator().manual_seed(SEED+epoch)).cuda()
            losses=[]
            for j in range(0,len(order),64):
                ix=order[j:j+64]; opt.zero_grad(set_to_none=True)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(head(xtr[ix]).flatten(),ytr[ix])
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite head loss')
                loss.backward(); opt.step(); losses.append(float(loss.detach()))
            sched.step()
            with torch.no_grad(): pr=head(xv).flatten().sigmoid().cpu().numpy()
            ap=float(average_precision_score(yv,pr))
            emit(f'resolution={size} epoch={epoch+1} loss={np.mean(losses):.6f} val_AUPRC={ap:.6f}')
            if ap>best:
                best=ap; best_epoch=epoch+1; best_state=copy.deepcopy(head.state_dict()); best_pr=pr.copy()
        head.load_state_dict(best_state)
        with torch.no_grad(): assert np.array_equal(head(xv).flatten().sigmoid().cpu().numpy(),best_pr)
        ckpts[str(size)]={k:v.cpu() for k,v in best_state.items()}
        pred=pd.DataFrame({'sample_id_hash':[__import__('hashlib').sha256(s.encode()).hexdigest() for s in c.iloc[val_ids].sample_id],
            'label':yv,'probability':best_pr,'split':'validation','resolution':size,'seed':SEED})
        all_predictions.append(pred)
        metrics.append(dict(resolution=size,main_resolution=(size==224),backbone='official_resnet50_imagenet1k_v1',
            performance_scope='frozen_feature_linear_probe_not_U09',train_n=len(train_ids),validation_n=len(val_ids),
            test_n_used=0,batch_size=16,precision='float32',inference_samples_per_sec=speed,
            inference_peak_mib=infer_memory,full_backward_peak_mib=train_memory,full_backward_batch_seconds=back_time,
            feature_pipeline_samples_per_sec=len(indices)/feature_seconds,val_auprc=best,
            val_auroc=float(roc_auc_score(yv,best_pr)),val_brier=float(brier_score_loss(yv,best_pr)),
            val_death_baseline=float(yv.mean()),best_head_epoch=best_epoch,status='PASS'))
        emit(json.dumps(metrics[-1])); del f,xtr,xv,ytr,head,features
    pd.DataFrame(metrics).to_csv(OUT/'resolution_benchmark.csv',index=False)
    pd.concat(all_predictions).to_parquet(run/'predictions.parquet',index=False)
    torch.save(dict(heads=ckpts,backbone_weights=config['weights'],config=config),run/'best.ckpt')
    (run/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    weights=list((ROOT/'06_runs/official_weights/checkpoints').glob('resnet50-*.pth'))
    manifest=dict(run_id=run.name,cohort_sha256=digest(ROOT/'02_cohort/cohort_index_v1.parquet'),
        backbone_code_sha256=digest(inspect.getsourcefile(resnet50)),weight_sha256={p.name:digest(p) for p in weights})
    (run/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (ROOT/'05_configs/cxr_resolution.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (OUT/'step35_acceptance.json').write_text(json.dumps(dict(step=35,status='PASS',run_path=str(run),
        main_resolution=224,measured_resolutions=[224,320],resource_budget=config['resource_budget'],
        limitation='Pilot frozen-feature head; complete baseline and resolution tuning remain steps67-68'),indent=2),encoding='utf-8')
    emit('STEP35 PASS'); log.close()

if __name__=='__main__': main()
