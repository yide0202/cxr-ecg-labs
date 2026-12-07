"""Full validation raw-input replay for the fixed five-seed revision candidate."""
import argparse,functools,json,time
import numpy as np,pandas as pd,torch
from src.data.features_checks import ROOT,digest
from src.data.dataloader_factory_temporal import make_dataloader
from src.models.complete_transformer_revision import RevisedCompleteTransformer
from src.training.run_transformer_revision import AUDIT,PLAN,RUNS,load_plan
from src.training.run_complete import reconcile
from src.training.trainer import write_json
from src.evaluation.evaluator import evaluate

def main(version):
    global AUDIT,PLAN,RUNS,load_plan
    if version=='v2':
        from src.training.run_transformer_lr_revision import AUDIT,PLAN,RUNS,load_plan
    elif version=='v3':
        from src.training.run_transformer_postln_confirmation import AUDIT,PLAN,RUNS,load_plan
    output=AUDIT/'candidate_raw_validation_replay.json'
    if output.exists():raise FileExistsError('Do not overwrite replay')
    p=load_plan(digest(PLAN));lock=json.loads((AUDIT/'candidate_lock.json').read_text())
    if lock['plan_sha256']!=digest(PLAN):raise ValueError('Stale candidate')
    rows=[];torch.set_num_threads(4)
    for n in range(1,6):
        rid=f"complete_transformer_{lock['recipe']}_seed{n:02d}";folder=RUNS/rid
        if version=='v3':
            from src.analysis.compare_transformer_postln_confirmation import folder_for
            folder=folder_for(n)
        m=json.loads((folder/'run_manifest.json').read_text());c=json.loads((folder/'config.json').read_text())
        if m['status']!='COMPLETE' or m['test_evaluations']!=0:raise ValueError('Incomplete run')
        for key in ['best.ckpt','predictions.parquet']:
            if digest(folder/key)!=m['artifacts'][key]:raise ValueError('Artifact changed')
        model=RevisedCompleteTransformer(c,p['encoder_sources'][c['seed_label']],load_initial=False).cuda()
        model.load_state_dict(torch.load(folder/'best.ckpt',map_location='cpu',weights_only=False)['model'],strict=True)
        model.eval()
        loader=make_dataloader('validation',batch_size=16,num_workers=2,
            modalities=['cxr','ecg','labs'],seed=c['seed'],augment=False,drop_last=False)
        metrics,pred=evaluate(model,loader,'cuda',False,model_id=rid,seed=c['seed'],threshold=.5)
        reconcile(pred,loader.dataset.cohort,'validation')
        cached=pd.read_parquet(folder/'predictions.parquet').set_index('sample_id_hash')
        actual=pred.set_index('sample_id_hash')
        if set(actual.index)!=set(cached.index):raise ValueError('Replay keys')
        aligned=cached.loc[actual.index]
        if not np.array_equal(actual.label,aligned.label):raise ValueError('Replay labels')
        delta=float(np.max(np.abs(actual.probability.to_numpy()-aligned.probability.to_numpy())))
        apdiff=abs(metrics['AUPRC']-m['validation']['AUPRC'])
        if delta>1e-6 or apdiff>1e-10:raise ValueError('Raw/cache probability or rank mismatch')
        rows.append({'run_id':rid,'rows':len(pred),'max_probability_difference':delta,
          'AUPRC_difference':apdiff,'run_manifest_sha256':digest(folder/'run_manifest.json')})
        print(json.dumps({'event':'raw_validation_replay','row':rows[-1]}),flush=True)
        del model,loader;torch.cuda.empty_cache()
    write_json(output,{'status':'PASS','rows':rows,'test_access':False,'scope':'All validation admissions, all five fixed candidate seeds, raw U08 inputs versus frozen feature-cache predictions','plan_sha256':digest(PLAN),'source_sha256':digest(__file__),'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--version',choices=['v1','v2','v3'],default='v1')
    main(parser.parse_args().version)
