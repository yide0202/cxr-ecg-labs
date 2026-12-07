"""Execute exactly one U11 step after the preceding acceptance record passes."""
import argparse,hashlib,json,time,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from src.data.features_checks import ROOT,digest,verify_lineage
from src.data.tri_modal_dataset import sample_hash
from src.data.mask_generator import (MODALITIES,COMBINATIONS,validate_masks,combination_masks,
    seven_combinations,missing_rate_masks,mask_digest,read_mask_file,load_frozen_masks)
from src.data.modality_dropout import ModalityDropout

AUD=ROOT/'01_inventory/u11';CFG=ROOT/'05_configs';MASK=ROOT/'04_masks';SEED=20260904
SOURCE=['src/data/mask_generator.py','src/data/modality_dropout.py','src/data/u11_audit.py']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rel(p):return Path(p).relative_to(ROOT).as_posix()
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
def ensure(ok,message):
    if not ok:raise ValueError(message)
def accept(step,outputs,**result):
    _,sha=verify_lineage()
    receipt={'step':step,'status':'PASS','cohort_sha256':sha,'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'outputs':{rel(p):digest(p) for p in outputs},'source_hashes':{p:digest(ROOT/p) for p in SOURCE},**result}
    write(AUD/f'step{step}_acceptance.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('outputs','source_hashes')},ensure_ascii=False),flush=True)
def prerequisite(step):
    c,sha=verify_lineage();g=read(ROOT/'01_inventory/u10/u10_preln1_v1/step82_acceptance.json')
    ensure(g['status']=='PASS' and g['may_enter_u11'] and g['cohort_sha256']==sha,'Current G6 is not passed')
    ensure(digest(ROOT/g['full_reference_manifest'])==g['full_reference_sha256'],'Current reference changed')
    for n in range(83,step):
        a=read(AUD/f'step{n}_acceptance.json');ensure(a['status']=='PASS' and a['cohort_sha256']==sha,'Previous step stale')
        for name,h in a['outputs'].items():ensure(digest(ROOT/name)==h,'Previous output changed: '+name)
    ensure(not (AUD/f'step{step}_acceptance.json').exists(),'Step already accepted; do not overwrite')
    return c,sha
def test_keys():
    c,_=verify_lineage();c=c[c.split.eq('test')];return [sample_hash(s) for s in c.sample_id]
def save_masks(path,payload):
    ensure(not path.exists() and not path.with_suffix('.csv').exists(),'Never replace masks')
    path.parent.mkdir(parents=True,exist_ok=True);np.savez(path,**payload)
    x=validate_masks(payload['availability_mask'])
    frame=pd.DataFrame({'sample_id_hash':payload['sample_id_hash'],'combination':payload['combination'],
        'split':payload['split'],**{m:x[:,i].astype(np.uint8) for i,m in enumerate(MODALITIES)}})
    frame.to_csv(path.with_suffix('.csv'),index=False)
    a,b,c=read_mask_file(path);ensure(a==list(payload['sample_id_hash']) and np.array_equal(b,x),'NPZ replay mismatch')
    csv=pd.read_csv(path.with_suffix('.csv'),dtype={'combination':str,'sample_id_hash':str})
    ensure(csv.sample_id_hash.tolist()==a and csv.combination.tolist()==c and np.array_equal(csv[list(MODALITIES)].to_numpy(),b),'CSV/NPZ mismatch')
    return [path,path.with_suffix('.csv')]

def step83():
    c,sha=prerequisite(83);rows={m:{'mask':[int(v) for v in m],'available_modalities':[s for s,v in zip(MODALITIES,m) if v=='1']} for m in COMBINATIONS}
    validate_masks([rows[m]['mask'] for m in COMBINATIONS])
    path=CFG/'combination_map.json'
    write(path,{'version':'v1','modality_order':MODALITIES,'combination_order':COMBINATIONS,'meaning':'1=available, 0=absent',
        'combinations':rows,'cohort_sha256':sha,'labs_internal_indicator':'Separate 50-dimensional within-modality indicator; never use as whole-modality mask.'})
    policy={'version':'v1','seed':SEED,'random_engine':'numpy.random.Generator(PCG64)','modality_order':list(MODALITIES),
        'combination_order':list(COMBINATIONS),'dropout':{'balanced':True,'probabilities':[1/7]*7,'retain_complete_probability':1/7,
          'missing_only_rule':'Uniform over the six incomplete masks; drops one or two modalities with equal probability.'},
        'missing_rates':[.1,.3,.5,.7,.9],'rate_denominator':'test admissions with at least one absent modality / all test admissions',
        'rounding':'floor(N * target_rate + 0.5), nearest integer with half upward','max_rounding_error':'.5 / N',
        'rate_membership':'Seeded permutation of sorted sample hashes; nested sets; same selected sample keeps same combination across rates.',
        'selection_uses_labels':False,'long_run_test':{'assignments':70000,'iid_max_absolute_frequency_error':.005},
        'data_hashes':read(CFG/'u10_preln1_v1/mainline_plan.json')['data_hashes'],
        'source_scope':'Local protocol glue; RNG and tensor operations directly use official NumPy/PyTorch, not a reproduction of a named missing-data model.',
        'official_sources':['https://github.com/numpy/numpy/blob/v2.2.6/numpy/random/_generator.pyx',
          'https://github.com/pytorch/pytorch/blob/v2.12.1/torch/nn/modules/transformer.py']}
    out=CFG/'missingness_config.yaml'
    with out.open('x',encoding='utf-8') as f:yaml.safe_dump(policy,f,sort_keys=False)
    accept(83,[path,out],combinations=7,mapping=rows)

def step84():
    prerequisite(84);keys=test_keys();checks=0
    for combination in COMBINATIONS:
        a=combination_masks(keys,combination,seed=SEED);b=combination_masks(keys,combination,seed=SEED)
        ensure(np.array_equal(a,b) and a.shape==(len(keys),3),'Fixed mask nondeterminism');checks+=1
    for bad in ('000','012','11','',None):
        try:combination_masks(keys,bad)
        except ValueError:checks+=1
        else:raise AssertionError('Invalid combination accepted')
    state=np.random.get_state();missing_rate_masks(keys,.5,seed=SEED)
    after=np.random.get_state();ensure(np.array_equal(state[1],after[1]) and state[2:]==after[2:],'Global RNG changed')
    accept(84,[ROOT/SOURCE[0]],deterministic_combination_checks=7,invalid_input_checks=5,global_rng_unchanged=True,
        output_shape=[len(keys),3],dtype='bool',original_inputs_written=False)

def step85():
    c,_=prerequisite(85);train=c[c.split.eq('train')];keys=[sample_hash(s) for s in train.sample_id]
    d=ModalityDropout(SEED);a=d.set_epoch(keys,1);b=ModalityDropout(SEED).set_epoch(keys,1)
    ensure(np.array_equal(a,b),'Training mask nondeterminism')
    reversed_result=ModalityDropout(SEED).set_epoch(keys[::-1],1)
    ensure(np.array_equal(a,reversed_result[::-1]),'Worker/order dependence')
    ensure(not np.array_equal(a,ModalityDropout(SEED).set_epoch(keys,2)),'Epoch does not change assignment')
    samples=[sample_hash('u11-unit-test-'+str(n)) for n in range(70000)]
    counts={}
    for balanced in (True,False):
        masks=ModalityDropout(SEED,balanced=balanced).set_epoch(samples,1)
        counts[str(balanced)]={s:int(np.sum(np.all(masks==np.array([int(v) for v in s]),axis=1))) for s in COMBINATIONS}
        frequencies=np.array(list(counts[str(balanced)].values()))/len(samples)
        ensure(np.max(np.abs(frequencies-1/7))<.005,'Long-run frequencies outside locked tolerance')
    # Real train batch verifies values and labels stay aligned, original buffers unchanged.
    from src.data.dataloader_factory_temporal import make_dataloader
    loader=make_dataloader('train',batch_size=16,num_workers=0,modalities=list(MODALITIES),seed=SEED,augment=False,drop_last=False)
    batch=next(iter(loader));original={k:v.clone() for k,v in batch.items() if torch.is_tensor(v)};out=d(batch)
    for k,v in original.items():ensure(torch.equal(batch[k],v),'Original batch mutated')
    for i,m in enumerate(MODALITIES):
        ensure(torch.equal(out[m][out['availability_mask'][:,i]],batch[m][out['availability_mask'][:,i]]),'Available tensor changed')
        ensure(torch.count_nonzero(out[m][~out['availability_mask'][:,i]])==0,'Absent tensor not zero')
    ensure(torch.equal(out['label'],batch['label']) and out['sample_id_hash']==batch['sample_id_hash'],'Label/key changed')
    try:d({**batch,'split':['test']*len(batch['label'])})
    except ValueError:pass
    else:raise AssertionError('Test dropout allowed')
    custom=ModalityDropout(SEED,probabilities=[1/6]*6+[0.]).set_epoch(keys,1)
    ensure((custom.sum(1)<=2).all(),'Missing-only mode retained all three')
    accept(85,[ROOT/SOURCE[1]],long_run_assignments=70000,combination_counts=counts,train_assignments=len(keys),
        actual_batch_checked=len(batch['label']),original_buffers_unchanged=True,validation_test_dropout_rejected=True,
        worker_order_invariant=True,missing_only_drops_one_or_two=True,
        note='7-way balanced sampling necessarily includes unchanged 111 with probability 1/7; dropout event itself removes one or two modalities.')

def step86():
    prerequisite(86);keys=test_keys();payload=seven_combinations(keys,seed=SEED)
    outputs=save_masks(MASK/'test_masks_7comb.npz',payload)
    frame=pd.DataFrame({'key':payload['sample_id_hash'],'combination':payload['combination']})
    ensure(frame.groupby('key').size().eq(7).all() and len(frame)==len(keys)*7,'Not seven records per sample')
    ensure(frame.groupby('key').combination.apply(lambda s:tuple(s)==COMBINATIONS).all(),'Order mismatch')
    accept(86,outputs,samples=len(keys),records=len(frame),exactly_seven_per_sample=True,
        mask_semantic_sha256=mask_digest(payload['sample_id_hash'],payload['availability_mask']),model_evaluation_performed=False)

def step87():
    prerequisite(87);keys=test_keys();outputs=[];counts=[];previous={};allkeys=set(keys)
    for pct in (10,30,50,70,90):
        x=missing_rate_masks(keys,pct/100,seed=SEED);repeat=missing_rate_masks(keys,pct/100,seed=SEED)
        ensure(np.array_equal(x,repeat),'Rate masks nondeterministic')
        ensure(np.array_equal(x,missing_rate_masks(keys[::-1],pct/100,seed=SEED)[::-1]),'Rate input-order dependence')
        actual=int(np.sum(~x.all(1)));target=int(np.floor(len(keys)*pct/100+.5))
        ensure(actual==target and abs(actual/len(keys)-pct/100)<=.5/len(keys)+1e-12,'Wrong missing proportion')
        now={k:tuple(row) for k,row in zip(keys,x) if not row.all()}
        ensure(set(previous)<=set(now) and all(now[k]==v for k,v in previous.items()),'Rates not nested/stable');previous=now
        payload={'sample_id_hash':np.array(keys),'availability_mask':x,'combination':np.array([''.join(str(int(v)) for v in row) for row in x]),'split':np.repeat('test',len(keys))}
        outputs+=save_masks(MASK/f'missing_rate_masks/missing_rate_{pct:02d}.npz',payload)
        counts.append({'target_percent':pct,'missing_samples':actual,'total_samples':len(keys),'actual_percent':100*actual/len(keys),'rounding_difference_pp':100*actual/len(keys)-pct})
    accept(87,outputs,rates=counts,nested_membership=True,missing_rule='Uniform among six incomplete combinations; at least one available.',
        small_issue='251 cannot represent every requested percentage exactly; locked nearest-integer counts used, not falsely reported as exact percentages.')

def step88():
    prerequisite(88);evaluation=read(CFG/'u10_preln1_v1/evaluation_lock.json');p=read(CFG/'u10_preln1_v1/mainline_plan.json')
    ref=read(CFG/'current_u10_reference.json')
    masks={'7comb':{'path':'04_masks/test_masks_7comb.npz','filter':None},
        'complete':{'path':'04_masks/test_masks_7comb.npz','filter':'111'}}
    masks.update({f'rate_{r}':{'path':f'04_masks/missing_rate_masks/missing_rate_{r:02d}.npz','filter':None} for r in (10,30,50,70,90)})
    for info in masks.values(): info['sha256']=digest(ROOT/info['path'])
    complete_training={'modality_dropout':False,'combination':'111','data_revision':'g3_storetime',
        'locked_run_configs':[e['config'] for e in evaluation['evaluation_runs'] if e['kind']=='complete'],
        'checkpoints':[{k:e[k] for k in ('run_id','checkpoint','checkpoint_sha256','seed')} for e in evaluation['evaluation_runs'] if e['kind']=='complete']}
    aware_training={'modality_dropout':True,'engine':'src.data.modality_dropout.ModalityDropout',
        'config_path':'05_configs/missingness_config.yaml','seed':SEED,'balanced':True,'probabilities':[1/7]*7,
        'base_complete_training_parameters':p['common'] if 'common' in p else p['configs']['seed01'],
        'model_seeds':p['seeds'],'train_split':'train','selection_split':'validation',
        'model_implementation_stage':'U12 not implemented or trained in U11','execution_enabled':False}
    methods={'complete_concat':{'training':'complete'},'complete_transformer_preln1':{'training':'complete'},
        'proposed_base':{'training':'missing_aware','stage':'planned_U12'},
        'moddrop_concat':{'training':'missing_aware','stage':'planned_U13'}}
    protocols={
        'complete_to_missing':{'notation':'complete→missing','training_profile':'complete','methods':['complete_concat','complete_transformer_preln1'],
            'test_suites':['7comb','rate_10','rate_30','rate_50','rate_70','rate_90'],
            'partial_input_forward':'U13 zero-fill adapter or explicit U12 missing-aware model required; do not bypass complete-only model guard.'},
        'missing_aware_to_missing':{'notation':'missing-aware→missing','training_profile':'missing_aware','methods':['proposed_base','moddrop_concat'],
            'test_suites':['7comb','rate_10','rate_30','rate_50','rate_70','rate_90']},
        'complete_to_complete':{'notation':'complete→complete','training_profile':'complete','methods':['complete_concat','complete_transformer_preln1'],
            'test_suites':['complete']}}
    registry={'version':'v1','cohort_sha256':p['cohort_sha256'],'full_reference':ref,'modality_order':list(MODALITIES),
        'training_profiles':{'complete':complete_training,'missing_aware':aware_training},'methods':methods,'test_suites':masks,'protocols':protocols,
        'scope':'Protocol/mask registration only. No missing-aware model trained or performance evaluated in U11.',
        'loader':'src.data.mask_generator.load_frozen_masks','frozen_manifest':'04_masks/mask_manifest_v1.json',
        'manifest_hash_binding':'Read expected SHA from step90 acceptance; verify before every evaluation; never regenerate masks per method.'}
    out=CFG/'protocol_registry.yaml'
    with out.open('x',encoding='utf-8') as f:yaml.safe_dump(registry,f,sort_keys=False,allow_unicode=True)
    accept(88,[out],protocols=list(protocols),training_profiles_explicit=True,test_mask_bindings_explicit=True,
        new_model_training_performed=False,note='Missing-aware training profile registered; model construction and missing-input forward remain U12/U13 work.')

def step89():
    prerequisite(89);r=yaml.safe_load((CFG/'protocol_registry.yaml').read_text(encoding='utf-8'));rows=[];expected=set(test_keys())
    for protocol,spec in r['protocols'].items():
        for suite in spec['test_suites']:
            info=r['test_suites'][suite];reference=None
            for method in spec['methods']:
                path=ROOT/info['path'];ensure(digest(path)==info['sha256'],'Registered mask hash changed')
                keys,x,combinations=read_mask_file(path)
                if info['filter']:
                    keep=np.array(combinations)==info['filter'];keys=[k for k,t in zip(keys,keep) if t];x=x[keep]
                ensure(set(keys)==expected,'Different test patient/sample set')
                semantic=mask_digest(keys,x)
                ensure(reference is None or semantic==reference,'Methods use different masks');reference=semantic
                rows.append({'protocol':protocol,'method':method,'suite':suite,'samples':len(set(keys)),'records':len(keys),
                    'mask_file':info['path'],'file_sha256':digest(path),'mask_semantic_sha256':semantic,'status':'PASS',
                    'scope':'registered input binding; not a claim about unexecuted future model predictions'})
    out=MASK/'mask_audit.csv';pd.DataFrame(rows).to_csv(out,index=False)
    accept(89,[out],audit_rows=len(rows),same_patients=True,same_combinations=True,same_random_masks=True,
        protocol_method_bindings_checked=True,future_prediction_fairness_not_yet_evaluated=True)

def step90():
    prerequisite(90);policy=yaml.safe_load((CFG/'missingness_config.yaml').read_text(encoding='utf-8'))
    for path,h in policy['data_hashes'].items(): ensure(digest(ROOT/path)==h,'Original preprocessing/data changed')
    paths=sorted([*MASK.glob('*.npz'),*MASK.glob('*.csv'),*(MASK/'missing_rate_masks').glob('*.npz'),*(MASK/'missing_rate_masks').glob('*.csv')])
    _,sha=verify_lineage();path=MASK/'mask_manifest_v1.json'
    write(path,{'status':'FROZEN','version':'v1','modality_order':MODALITIES,'cohort_sha256':sha,'seed':SEED,
        'files':{rel(p):digest(p) for p in paths},'source_hashes':{p:digest(ROOT/p) for p in SOURCE},
        'configuration_hashes':{rel(p):digest(p) for p in [CFG/'combination_map.json',CFG/'missingness_config.yaml',CFG/'protocol_registry.yaml']},
        'full_reference':read(CFG/'current_u10_reference.json'),'future_use':'Read frozen NPZ via load_frozen_masks with external expected manifest SHA; no per-method regeneration.',
        'mask_scope':'Synthetic controlled modality availability over real frozen test admissions; not observed clinical missingness.'})
    mh=digest(path)
    for item in [p for p in paths if p.suffix=='.npz']:load_frozen_masks(ROOT,rel(item),expected_manifest_sha256=mh)
    # Negative guard test uses a TEMPORARY copy; never tamper with a real frozen mask.
    with tempfile.TemporaryDirectory(prefix='u11_negative_') as td:
        root=Path(td);(root/'04_masks').mkdir();(root/'04_masks/mask_manifest_v1.json').write_bytes(path.read_bytes())
        (root/'04_masks/test_masks_7comb.npz').write_bytes(b'deliberately-invalid-unit-test')
        try:load_frozen_masks(root,'04_masks/test_masks_7comb.npz',expected_manifest_sha256=mh)
        except ValueError:pass
        else:raise AssertionError('Tampered mask accepted')
    with path.with_suffix('.sha256').open('x',encoding='ascii') as f:f.write(mh+'  mask_manifest_v1.json\n')
    accept(90,[path,path.with_suffix('.sha256')],gate='G7',mask_files=sum(p.suffix=='.npz' for p in paths),
        total_hashed_files=len(paths),manifest_sha256=mh,all_frozen_files_readable=True,tamper_rejected=True,
        original_data_unchanged=True,U11_complete=True,U12_started=False)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('step',type=int,choices=range(83,91));step=a.parse_args().step
    globals()['step'+str(step)]()
