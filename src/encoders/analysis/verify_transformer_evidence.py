"""Supplemental integrity checks, without modifying any locked training source."""
import argparse,json,time
import numpy as np,torch
from src.data.features_checks import ROOT,digest
from src.training.trainer import write_json
from src.data.complete_feature_cache import verify_cache,cache_path
from src.training.run_transformer_lr_revision import PLAN,AUDIT,RUNS,load_plan

def lock_check(version):
    base=ROOT/f'01_inventory/u10/transformer_revision_{version}'
    pilot=json.loads((base/'pilot_comparison.json').read_text())
    lockpath=base/'candidate_lock.json'
    lock=json.loads(lockpath.read_text()) if lockpath.exists() else None
    if lock and digest(base/'pilot_comparison.json')!=lock['pilot_comparison_sha256']:raise ValueError('Pilot changed')
    plan=ROOT/f'05_configs/transformer_revision_{version}_plan.json'
    if digest(plan)!=pilot['plan_sha256'] or (lock and digest(plan)!=lock['plan_sha256']):raise ValueError('Lock plan')
    source=ROOT/('src/analysis/compare_transformer_revision.py' if version=='v1' else 'src/analysis/compare_transformer_lr_revision.py')
    if digest(source)!=pilot['analysis_source_sha256']:raise ValueError('Analysis source changed')
    rows=pilot['rows']
    recipes=json.loads(plan.read_text())['recipes']
    ref=pilot['reference_rows'] if version=='v1' else [r for r in rows if r['recipe']=='original_transformer']
    bound=np.mean([r['validation_Brier'] for r in ref]);apbound=np.mean([r['validation_AUPRC'] for r in ref])
    eligible=[]
    for recipe in recipes:
        if recipe=='postln1':continue
        group=[r for r in rows if r['recipe']==recipe]
        ap=float(np.mean([r['validation_AUPRC'] for r in group]));bs=float(np.mean([r['validation_Brier'] for r in group]))
        if bs<=bound and (version=='v1' or ap>apbound):eligible.append((-ap,bs,recipe))
    eligible.sort()
    if not lock:
        if eligible or pilot['status']!='NO_QUALIFYING_CANDIDATE':raise ValueError('Missing/incorrect lock')
        return {'version':version,'candidate':None,'winner_recomputed':True,'status':'NO_QUALIFYING_CANDIDATE',
                'pilot_sha256':digest(base/'pilot_comparison.json'),'analysis_sha256':digest(source)}
    if not eligible or lock['recipe']!=eligible[0][2]:raise ValueError('Candidate not deterministic winner')
    return {'version':version,'candidate':lock['recipe'],'candidate_lock_sha256':digest(base/'candidate_lock.json'),
            'pilot_sha256':digest(base/'pilot_comparison.json'),'analysis_sha256':digest(source),'winner_recomputed':True}

def main(stage,version):
    global PLAN,AUDIT,RUNS,load_plan
    if version=='v3':
        from src.training.run_transformer_postln_confirmation import PLAN,AUDIT,RUNS,load_plan
    p=load_plan(digest(PLAN));output=AUDIT/f'evidence_checks_{stage}.json'
    if output.exists():raise FileExistsError('No overwrite')
    locks=[lock_check('v1'),lock_check('v2')];candidate=locks[-1]['candidate']
    if version=='v3':
        lock=json.loads((AUDIT/'candidate_lock.json').read_text())
        if lock['recipe']!=p['candidate'] or lock['recipe']!='postln2' or lock['plan_sha256']!=digest(PLAN):raise ValueError('v3 fixed candidate')
        candidate=lock['recipe'];locks.append({'version':'v3','candidate':candidate,'fixed_adaptive_candidate':True,
             'candidate_lock_sha256':digest(AUDIT/'candidate_lock.json'),'plan_sha256':digest(PLAN)})
    folders=[RUNS/f'complete_transformer_{r}_seed{n:02d}' for r in p['recipes'] for n in [1,3]] if stage=='pilot' else [RUNS/f'complete_transformer_{candidate}_seed{n:02d}' for n in range(1,6)]
    if version=='v3':
        if stage!='final':raise ValueError('v3 only final evidence')
        from src.analysis.compare_transformer_postln_confirmation import folder_for
        folders=[folder_for(n) for n in range(1,6)]
    checks=[];torch.set_num_threads(2)
    for path in folders:
        m=json.loads((path/'run_manifest.json').read_text());c=json.loads((path/'config.json').read_text())
        if m['status']!='COMPLETE':raise ValueError('Incomplete')
        h=json.loads((path/'history.json').read_text())
        nonzero=all(np.isfinite(r['max_preclip_grad_norm']) and r['max_preclip_grad_norm']>0 for r in h)
        decreased=h[-1]['train_loss']<h[0]['train_loss']
        if not nonzero or not decreased:raise ValueError('Dead gradient or no loss decrease')
        src=p['encoder_sources'][c['seed_label']];verify_cache(c,src)
        statecheck=None
        if stage=='final':
            best=torch.load(path/'best.ckpt',map_location='cpu',weights_only=False)['model'];checked=0
            for modality,s in src.items():
                initial=torch.load(ROOT/s['checkpoint'],map_location='cpu',weights_only=False)['model']
                prefix='encoders.'+modality+'.'
                for k,value in best.items():
                    if k.startswith(prefix):
                        if not torch.equal(value,initial[k[len(prefix):]]):raise ValueError('Frozen encoder state changed: '+k)
                        checked+=1
                del initial
            statecheck={'tensor_count':checked,'all_bitwise_equal_to_initial':True};del best
        checks.append({'run_id':m['run_id'],'positive_finite_gradients_every_epoch':nonzero,'training_loss_decreased':decreased,
             'first_train_loss':h[0]['train_loss'],'last_train_loss':h[-1]['train_loss'],
             'frozen_encoder_state':statecheck,'cache_manifest_sha256':digest(cache_path(c['seed_label'])/'manifest.json'),
             'run_manifest_sha256':digest(path/'run_manifest.json'),'candidate_lock_sha256':locks[-1]['candidate_lock_sha256']})
    old=ROOT/'06_runs/complete_runs/complete_transformer/history.json'
    control=ROOT/'06_runs/complete_runs/transformer_revision_v1/complete_transformer_postln1_seed01/history.json'
    a=json.loads(old.read_text());b=json.loads(control.read_text())
    fields=['loss','AUPRC','AUROC','Brier','Sensitivity','Specificity']
    if len(a)!=len(b):raise ValueError('Legacy epoch count')
    differences=[abs(x['validation'][k]-y['validation'][k]) for x,y in zip(a,b) for k in fields]
    differences += [abs(x[k]-y[k]) for x,y in zip(a,b) for k in ['train_loss','max_preclip_grad_norm']]
    if max(differences)!=0 or any(x['best_epoch']!=y['best_epoch'] for x,y in zip(a,b)):raise ValueError('Legacy control drift')
    legacy={'epochs':len(a),'maximum_absolute_metric_difference':max(differences),'best_epochs_equal':True,
       'old_history_sha256':digest(old),'control_history_sha256':digest(control)}
    result={'status':'PASS','stage':stage,'plan_sha256':digest(PLAN),'locks':locks,'runs':checks,'legacy_control':legacy,
            'test_access':False,'source_sha256':digest(__file__),'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    write_json(output,result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['pilot','final']);a.add_argument('--version',choices=['v2','v3'],default='v2')
    args=a.parse_args();main(args.stage,args.version)
