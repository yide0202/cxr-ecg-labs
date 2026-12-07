"""Read-only U10 Transformer mechanics diagnostics; no fitting or test access."""
import copy, json, math, time
from pathlib import Path
import numpy as np
import torch, yaml
from torch.nn import functional as F
from src.data.features_checks import ROOT, digest
from src.models.complete_baselines import CompleteBaseline
from src.models.projection_heads import MODALITIES
from src.training.trainer import write_json
from src.utils.seed import seed_everything

OUT=ROOT/'01_inventory/u10/transformer_revision_v1'
def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    target=OUT/'mechanics_diagnostic.json'
    if target.exists(): raise FileExistsError(target)
    plan=json.loads((ROOT/'05_configs/complete_seed_plan.json').read_text())
    result={'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'test_access':False,
        'evaluation_type':'mechanics_and_observed_train_validation_diagnostics','models':[],
        'source_hashes':{p:digest(ROOT/p) for p in ['src/models/complete_baselines.py','src/models/projection_heads.py','src/training/trainer.py','src/training/complete_locked.py']}}
    for run_id in ['complete_concat','complete_transformer','complete_transformer_staged','complete_concat_frozen_seed03','complete_transformer_staged_seed03']:
        folder=ROOT/'06_runs/complete_runs'/run_id
        config=yaml.safe_load((folder/'config.yaml').read_text())
        seed_everything(config['seed'])
        model=CompleteBaseline(config,plan['encoder_sources'][config['seed_label']])
        cache=ROOT/'03_processed/complete_features/v1_g3'/config['seed_label']/'train.npz'
        with np.load(cache,allow_pickle=False) as data:
            batch={**{'feature_'+m:torch.from_numpy(data[m][:128].copy()) for m in MODALITIES},
                'availability_mask':torch.ones(128,3,dtype=torch.bool),
                'label':torch.tensor(data['labels'][:128],dtype=torch.float32)}
        row={'run_id':run_id,'seed':config['seed'],'declared_strategy':config['strategy'],
             'all_parameters':sum(p.numel() for p in model.parameters()),
             'head_parameters':sum(p.numel() for n,p in model.named_parameters() if not n.startswith('encoders.')),
             'config':config,'diagnostics':[]}
        # Initial features identical, because only fusion/projections are random.
        # Best checkpoint cached probes allowed only for actually frozen encoders.
        variants=['initial']+(['best'] if config['strategy']=='frozen' else [])
        for variant in variants:
            if variant=='best':
                state=torch.load(folder/'best.ckpt',map_location='cpu',weights_only=False)
                model.load_state_dict(state['model'],strict=True)
            model.config['strategy']='frozen';model.eval();model.prepare_epoch(1)
            tokens=model.projected_tokens(batch)
            current={'variant':variant,'raw_rms':{},'projected_rms':{}}
            for m in MODALITIES:
                current['raw_rms'][m]=float(batch['feature_'+m].square().mean().sqrt())
                current['projected_rms'][m]=float(tokens[m].square().mean().sqrt())
            logits=model(batch)
            loss=F.binary_cross_entropy_with_logits(logits,batch['label'])
            model.zero_grad(set_to_none=True);loss.backward()
            current.update(logit_min=float(logits.min().detach()),logit_max=float(logits.max().detach()),
                mean_probability=float(logits.sigmoid().mean().detach()),BCE=float(loss.detach()),
                projection_grad_norms={m:float(model.projections.heads[m].weight.grad.norm()) for m in MODALITIES})
            if config['family']=='complete_transformer':
                x=torch.stack([tokens[m].detach() for m in MODALITIES],1)
                x=torch.cat([model.cls_token.detach().expand(len(x),-1,-1),x],1)
                layer=model.fusion.layers[0]
                with torch.no_grad():
                    _,attn=layer.self_attn(x,x,x,need_weights=True,average_attn_weights=False)
                    cls=attn[:,:,0]
                    current['cls_attention_mean_by_token']=cls.mean((0,1)).tolist()
                    current['cls_attention_std_across_samples']=cls.std(0).mean(0).tolist()
                    current['cls_attention_normalized_entropy']=float((-(cls*cls.clamp_min(1e-30).log()).sum(-1)/math.log(4)).mean())
                    perm=x[:,[0,3,1,2]]
                    current['post_projection_permutation_max_logit_change']=float((model.output(model.fusion(x)[:,0])-model.output(model.fusion(perm)[:,0])).abs().max())
                # Causal computational graph witness: alter non-CLS row updates only.
                with torch.no_grad():
                    z=layer(x)
                    z2=z.clone();z2[:,1:]+=123.
                    current['one_layer_non_cls_final_row_perturbation_logit_change']=float((model.output(model.fusion.norm(z)[:,0])-model.output(model.fusion.norm(z2)[:,0])).abs().max())
                current['layer_count']=len(model.fusion.layers)
                current['norm_first']=layer.norm_first
                current['cls_grad_norm']=float(model.cls_token.grad.norm())
            row['diagnostics'].append(current)
        hist=json.loads((folder/'history.json').read_text())
        row['history_selected']=[{k:r[k] for k in ['epoch','train_loss','validation','learning_rates','trainable_parameters','max_preclip_grad_norm']} for r in hist if r['epoch'] in [1,2,3,4,5,10,len(hist)]]
        row['metrics']=json.loads((folder/'metrics.json').read_text())
        result['models'].append(row)
    write_json(target,result)
    print(json.dumps({'output':str(target),'models':[{'run_id':r['run_id'],'head_parameters':r['head_parameters'],'diagnostics':r['diagnostics']} for r in result['models']]},allow_nan=False),flush=True)
if __name__=='__main__':main()

