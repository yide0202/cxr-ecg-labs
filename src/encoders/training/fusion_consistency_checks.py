"""Step96 target construction and finite/stop-gradient acceptance only."""
import json
import numpy as np
import pandas as pd
import torch
from src.training.fusion_locked import ROOT,AUD,RUN,PLAN,require,accept,plan,once,digest,rel
from src.training.trainer import move_batch
from src.models.complete_baselines import CompleteBaseline
from src.data.complete_feature_cache import make_feature_loader,cache_path
from src.training.consistency_loss import consistency_loss

def main():
    require(95);p=plan();torch.set_num_threads(4)
    checks={}
    for weight in (0.,.1,.5):
        student=torch.tensor([-.2,.5,0.],requires_grad=True)
        teacher=torch.tensor([.8,.1,.6],requires_grad=True)
        mask=torch.tensor([[True,False,False],[False,True,True],[True,True,True]])
        cons=consistency_loss(student,teacher,mask);(weight*cons).backward()
        assert teacher.grad is None and student.grad[2]==0 and torch.isfinite(student.grad).all()
        assert weight==0 or student.grad[:2].abs().sum()>0
        checks[str(weight)]={'finite_loss':float(cons.detach()),'teacher_grad_none':True,'full_view_grad_zero':True}
    extreme=torch.tensor([-1000.,1000.],requires_grad=True)
    e=consistency_loss(extreme,torch.tensor([0.,1.]),torch.tensor([[True,False,False],[False,True,False]]));e.backward()
    assert torch.isfinite(e) and torch.isfinite(extreme.grad).all()
    full=torch.zeros(2,requires_grad=True)
    z=consistency_loss(full,torch.tensor([.2,.3]),torch.ones(2,3,dtype=torch.bool));z.backward()
    assert z==0 and torch.equal(full.grad,torch.zeros_like(full))
    target=p['teacher'];config=target['config'];sources=p['encoder_sources']['seed01']
    if digest(ROOT/target['checkpoint'])!=target['checkpoint_sha256']: raise ValueError('Frozen teacher changed')
    model=CompleteBaseline(config,sources).cuda()
    state=torch.load(ROOT/target['checkpoint'],map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'],strict=True);model.requires_grad_(False);model.eval()
    loader=make_feature_loader(config,sources,'train');records=[]
    with torch.no_grad():
        for batch in loader:
            logits=model(move_batch(batch,'cuda')).double().cpu();prob=logits.sigmoid().numpy()
            for key,y,q,l in zip(batch['sample_id_hash'],batch['label'].int().tolist(),prob,logits.tolist()):
                records.append({'sample_id_hash':key,'label':y,'probability':float(q),'logit':float(l),
                    'split':'train','modality_mask':'111','model_id':target['run_id'],'seed':target['seed']})
    frame=pd.DataFrame(records).sort_values('sample_id_hash').reset_index(drop=True)
    if len(frame)!=5416 or not frame.sample_id_hash.is_unique: raise ValueError('Teacher target coverage')
    # Compare to the SAME frozen teacher's actual previous train predictions.
    previous=pd.read_parquet((ROOT/target['checkpoint']).parent/'train_predictions.parquet').set_index('sample_id_hash')
    old=previous.loc[frame.sample_id_hash]
    if not np.array_equal(old.label.to_numpy(),frame.label.to_numpy()): raise ValueError('Teacher target labels changed')
    difference=float(np.max(np.abs(old.probability.to_numpy()-frame.probability.to_numpy())))
    if difference>1e-6: raise ValueError('Teacher prediction replay mismatch')
    if any(q.grad is not None or q.requires_grad for q in model.parameters()): raise ValueError('Teacher not frozen')
    out=RUN/'teacher_targets';out.mkdir(parents=True,exist_ok=False)
    frame.to_parquet(out/'train_predictions.parquet',index=False)
    once(out/'manifest.json',{'status':'COMPLETE','plan_sha256':digest(PLAN),
        'teacher_checkpoint':target['checkpoint'],'teacher_checkpoint_sha256':target['checkpoint_sha256'],
        'teacher_feature_cache_manifest_sha256':digest(cache_path('seed01')/'manifest.json'),
        'teacher_seed_label':'seed01','student_seed_policy':'Same teacher for all; key join, never substitute other seed features',
        'predictions_sha256':digest(out/'train_predictions.parquet'),'samples':len(frame),'split':'train',
        'max_abs_replay_difference':difference,'teacher_gradients':False,'test_access':False,
        'supervision_kind':'stopped teacher probability; not evaluation ground truth'})
    once(AUD/'step95_notes.json',{'severity':'warning','issue':'Best checkpoint epoch1; later training overfit.',
        'handling':'Keep the pre-registered validation-selected checkpoint and early stopping; no extra search.',
        'source':'06_runs/proposed_base_seed01/metrics.json'})
    accept(96,[ROOT/'src/training/consistency_loss.py',out/'manifest.json',out/'train_predictions.parquet',
        ROOT/'src/training/u12_consistency_audit.py'],
        stopped_gradient_tests=checks,extreme_logits_finite=True,all_complete_consistency_zero=True,
        teacher_samples=5416,teacher_replay_max_abs_difference=difference,teacher_uses_own_seed01_features=True,issues=[])

if __name__=='__main__': main()
