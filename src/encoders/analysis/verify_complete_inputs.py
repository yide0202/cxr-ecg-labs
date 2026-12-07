"""Small external U10 lock guards; never modify the frozen training plan/code.

Added after the initial read-only audit. Original run checks remain unchanged.
This checks current provenance before locking and optionally replays 128 train
cache rows per available seed; no model fitting or test-set access occurs.
"""
import argparse, copy, hashlib, json, time
from pathlib import Path
import yaml

ROOT = Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
PLAN = ROOT / '05_configs/complete_seed_plan.json'
EXPECTED = 'b72e36ff867dee85fa2be3ed2add332e96833ef704834242fac07da3d2e4982d'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def require(value, message):
    if not value:raise ValueError(message)

def validate_identity(manifest, cfg, directory_name, config_sha, plan_sha):
    require(manifest['status']=='COMPLETE','Incomplete run')
    for key in ('run_id','family','strategy','seed','seed_label','step','cohort_sha256'):
        require(manifest[key]==cfg[key], 'Manifest identity mismatch: '+key)
    require(manifest['run_id']==directory_name,'Directory/run_id mismatch')
    require(manifest['configuration_sha256']==config_sha,'Configuration hash mismatch')
    require(manifest['plan_sha256']==plan_sha,'Run/plan mismatch')
    require(manifest['test_evaluations']==0,'Training manifest includes test evaluation')

def guard():
    from src.training.complete_locked import config_for
    require(sha(PLAN)==EXPECTED,'Original plan changed')
    plan=read(PLAN)
    summary=ROOT/'07_analysis/unimodal_g3_statistics.json'
    require(sha(summary)==plan['unimodal_summary_sha256'],'Unimodal summary changed')
    checks={'plan':sha(PLAN),'unimodal_summary':sha(summary)}
    completed=[];tested=0
    for run in sorted((ROOT/'06_runs/complete_runs').iterdir()):
        if not run.is_dir():continue
        manifest=read(run/'run_manifest.json');cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8'))
        number=plan['seeds'].index(cfg['seed'])+1
        require(cfg==config_for(plan,cfg['family'],cfg['strategy'],number),'Unplanned configuration')
        validate_identity(manifest,cfg,run.name,sha(run/'config.yaml'),EXPECTED)
        require(manifest['source_hashes']==plan['source_hashes'],'Source identity mismatch')
        require(manifest['encoder_initialization']==plan['encoder_sources'][cfg['seed_label']], 'Encoder source identity mismatch')
        checks[str(run.relative_to(ROOT))+'/run_manifest.json']=sha(run/'run_manifest.json')
        completed.append(run.name)
        if not tested:
            for field in ('run_id','family','strategy','seed','seed_label','step','cohort_sha256','plan_sha256','configuration_sha256'):
                changed=copy.deepcopy(manifest);changed[field]='intentionally-invalid'
                try:validate_identity(changed,cfg,run.name,sha(run/'config.yaml'),EXPECTED)
                except ValueError:tested+=1
                else:raise AssertionError('Negative guard test did not reject '+field)
    require(len(completed)>=7,'Strategy runs are not all complete')
    for step in (76,77,78):
        gate_path=ROOT/f'01_inventory/u10/step{step}_acceptance.json';gate=read(gate_path)
        manifest_path=ROOT/'06_runs/complete_runs'/gate['run_id']/'run_manifest.json'
        require(gate['status']=='PASS' and sha(manifest_path)==gate['run_manifest_sha256'],'Preceding gate changed')
        require(read(manifest_path)['plan_sha256']==EXPECTED,'Preceding gate belongs to another plan')
        checks[str(gate_path.relative_to(ROOT))]=sha(gate_path)
    return {'status':'PASS','check':'external_prelock_provenance','completed_runs':completed,
            'negative_identity_tests_passed':tested,'checked_sha256':checks,
            'scope':'Current lock invocation guard; original frozen training code is not patched.'}

def cache_replay():
    import numpy as np, torch
    from torch.utils.data import DataLoader, Subset
    from src.training.complete_locked import config_for
    from src.training.run_complete import raw_loader
    from src.models.complete_baselines import CompleteBaseline
    from src.data.complete_feature_cache import CompleteFeatureDataset
    from src.data.collate import collate
    from src.training.trainer import move_batch
    from src.utils.seed import seed_everything
    require(sha(PLAN)==EXPECTED,'Original plan changed');plan=read(PLAN)
    torch.set_num_threads(4);results=[]
    for folder in sorted((ROOT/'03_processed/complete_features/v1_g3').iterdir()):
        if not folder.is_dir():continue
        number=int(folder.name.removeprefix('seed'))
        cfg=config_for(plan,'complete_concat','frozen',number);sources=plan['encoder_sources'][folder.name]
        seed_everything(cfg['seed']);cached=CompleteFeatureDataset(cfg,sources,'train')
        dataset=raw_loader(cfg,'train').dataset
        indices=np.sort(np.random.default_rng(20260908).choice(len(dataset),size=128,replace=False))
        loader=DataLoader(Subset(dataset,indices.tolist()),batch_size=16,shuffle=False,num_workers=0,collate_fn=collate)
        model=CompleteBaseline(cfg,sources).cuda().eval();position=0
        errors={m:0. for m in ('cxr','ecg','labs')}
        with torch.inference_mode():
            for batch in loader:
                rows=indices[position:position+len(batch['label'])];position+=len(rows)
                require(batch['sample_id_hash']==[cached.keys[i] for i in rows],'Replay key mismatch')
                require(np.array_equal(batch['label'].numpy(),cached.labels[rows]),'Replay label mismatch')
                actual=model.raw_features(move_batch(batch,'cuda'))
                for m in errors:
                    x=actual[m].cpu().numpy();expected=cached.features[m][rows]
                    np.testing.assert_allclose(x,expected,rtol=1e-5,atol=1e-6)
                    errors[m]=max(errors[m],float(np.abs(x-expected).max()))
        results.append({'seed_label':folder.name,'train_rows_replayed':position,'max_absolute_feature_error':errors,
                        'rtol':1e-5,'atol':1e-6,'cache_manifest_sha256':sha(folder/'manifest.json')})
        del model,loader,dataset,cached;torch.cuda.empty_cache()
    require(bool(results),'No train feature cache found')
    return {'status':'PASS','check':'deterministic_train_cache_subset','results':results,
            'coverage':'128 train rows per available seed cache, not full training-value equivalence',
            'optimizer_updates':0,'test_access':False}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['guard','cache_replay']);parser.add_argument('--record',required=True)
    args=parser.parse_args();out=(ROOT/'01_inventory/u10'/args.record).resolve()
    require(out.parent==(ROOT/'01_inventory/u10').resolve() and not out.exists(),'Unsafe or existing output')
    result=globals()[args.action]();result.update(recorded_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),helper_sha256=sha(__file__),plan_sha256=EXPECTED)
    with out.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
