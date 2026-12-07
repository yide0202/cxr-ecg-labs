"""Complete the four approved G3 Labs seeds by reusing the exact seed01 trainer."""
import argparse, hashlib, importlib.metadata, json, sys, time
import torch, yaml
from src.training import run_temporal_labs as single

ROOT=single.ROOT
QUEUE=ROOT/'05_configs/labs_g3_five_seed_plan.json'
WRAPPER='src/training/run_g3_labs_seeds.py'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def hashes(paths):return {str(p.relative_to(ROOT)).replace('\\','/'):single.digest(p) for p in paths}

def initialize():
    if QUEUE.exists():raise FileExistsError('Preserve locked five-seed plan')
    old=read(single.PLAN);base=yaml.safe_load(single.CFG.read_text(encoding='utf-8'))
    run=ROOT/'06_runs'/single.RUN_ID;manifest=read(run/'run_manifest.json')
    assert manifest['status']=='COMPLETE' and all(manifest['acceptance'].values())
    for name,sha in manifest['artifacts'].items():assert single.digest(run/name)==sha
    for path,sha in old['data_hashes'].items():assert single.digest(ROOT/path)==sha
    for path,sha in old['preservation_hashes'].items():assert single.digest(ROOT/path)==sha
    for path,sha in old['source_hashes'].items():
        if path!='src/data/repair_g3_labs.py':assert single.digest(ROOT/path)==sha
    post=read(ROOT/'01_inventory/u09/g3_postrun_verification.json')
    assert single.digest(ROOT/'src/data/repair_g3_labs.py')==post['postrun_source_changes']['src/data/repair_g3_labs.py']['current_sha256']
    spec=read(ROOT/'05_configs/env-spec.json')
    sh=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:8]
    assert sh==old['environment_spec_hash']
    env=read(run/'environment.txt');assert sys.version==env['python'] and torch.__version__==env['torch']
    for pkg,version in env['packages'].items():assert importlib.metadata.version(pkg)==version
    seeds=read(ROOT/'05_configs/unimodal_seed_plan.json')['seeds']
    assert seeds==list(range(20260904,20260909)) and seeds[0]==base['seed']
    source=hashes([ROOT/p for p in single.SOURCE+[WRAPPER]])
    protected=dict(old['preservation_hashes'])
    protected.update(hashes([p for p in run.iterdir() if p.is_file()]))
    rows=[{'run_id':single.RUN_ID,'seed':seeds[0],'seed_label':'seed01','reused':True,
           'manifest_sha256':single.digest(run/'run_manifest.json')}]
    for i,seed in enumerate(seeds[1:],2):
        rid=f'labs_seed{i:02d}_g3_focal';cp=ROOT/f'05_configs/{rid}.yaml';pp=ROOT/f'05_configs/{rid}_plan.json'
        assert not cp.exists() and not pp.exists() and not (ROOT/'06_runs'/rid).exists()
        cfg={**base,'run_id':rid,'seed':seed,'seed_label':f'seed{i:02d}','step':73,
             'scope':'Fixed-recipe G3 Labs five-seed completion; train/validation only; no search or test access.'}
        single.once(cp,yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
        plan={**old,'run_id':rid,'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
              'configuration_sha256':single.digest(cp),'source_hashes':source,'preservation_hashes':protected,
              'independent_seeds':5,'seed01_reused':True,'seed01_plan_sha256':single.digest(single.PLAN),
              'scope':'One of four additional fixed seeds; data, model, loss and optimization identical to G3 seed01.'}
        single.once(pp,json.dumps(plan,indent=2,ensure_ascii=False,allow_nan=False))
        rows.append({'run_id':rid,'seed':seed,'seed_label':cfg['seed_label'],'reused':False,
                     'plan_path':str(pp.relative_to(ROOT)).replace('\\','/'),'plan_sha256':single.digest(pp)})
    queue={'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'runs':rows,'new_runs':4,
           'environment_rebuilt':False,'test_evaluations':0,'selection_splits':['train','validation'],
           'cohort_sha256':base['cohort_sha256'],'source_hashes':source,
           'policy':'Report every fixed seed including failures. Use original per-run finite-gradient, loss-decrease and validation-AP-above-prevalence checks. Report sample SD and range without inventing a post-hoc stability cutoff. No automatic U10 launch.'}
    single.once(QUEUE,json.dumps(queue,indent=2,ensure_ascii=False,allow_nan=False))
    print(json.dumps({'status':'LOCKED','queue_sha256':single.digest(QUEUE),'runs':rows}),flush=True)

def train(label,expected):
    if single.digest(QUEUE)!=expected:raise ValueError('Queue plan changed')
    queue=read(QUEUE)
    row=next(r for r in queue['runs'] if r['seed_label']==label)
    if row['reused']:raise ValueError('Seed01 must be preserved, not retrained')
    single.RUN_ID=row['run_id'];single.CFG=ROOT/f"05_configs/{row['run_id']}.yaml"
    single.PLAN=ROOT/row['plan_path'];single.SOURCE=single.SOURCE+[WRAPPER]
    single.train(row['plan_sha256'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--initialize',action='store_true');p.add_argument('--seed-label');p.add_argument('--queue-sha')
    a=p.parse_args()
    if a.initialize:initialize()
    elif a.seed_label and a.queue_sha:train(a.seed_label,a.queue_sha)
    else:p.error('Use --initialize or --seed-label and --queue-sha')
