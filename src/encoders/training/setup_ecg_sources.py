"""Download commit-pinned official sources; lock ECG recipe before any research fit."""
from pathlib import Path
import hashlib, json, urllib.request, yaml
from src.data.features_checks import ROOT

COMMIT='199eab6bd1ef2a06754f4d27104cbdcdd8f17097'
SYMILE='d12e2c8b0a528cd536ccc5175f910f38f07bb6cb'
COHORT='76d9bbb664eebdb077c9155f72fd2ad6c64b4c3ce330ab1cd1e514bfff9ce954'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def exclusive(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:raise FileExistsError('Refusing different existing artifact: '+str(path))
    else:
        with path.open('xb') as f:f.write(data)
def main():
    inv=ROOT/'01_inventory/u09/official_sources'
    files={'cava_Ribeiro_Support.py':'Modeling/MODELS/Ribeiro_Support.py',
        'cava_Ribeiro_Classifier.py':'Modeling/MODELS/Ribeiro_Classifier.py',
        'cava_GenericModel.py':'Modeling/MODELS/GenericModel.py','cava_LICENSE':'LICENSE',
        'cava_README.md':'README.md'}
    records={}
    for local,remote in files.items():
        url=f'https://raw.githubusercontent.com/cavalab/ecg-survival-benchmark/{COMMIT}/{remote}'
        data=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Topic1-Reproduction'}),timeout=60).read()
        exclusive(inv/local,data);records[local]={'url':url,'sha256':sha(inv/local)}
    url=f'https://raw.githubusercontent.com/rajesh-lab/symile/{SYMILE}/experiments/models/symile_mimic_model.py'
    data=urllib.request.urlopen(url,timeout=60).read()
    exclusive(inv/'symile_mimic_ecg_reference.py',data)
    records['symile_mimic_ecg_reference.py']={'url':url,'sha256':sha(inv/'symile_mimic_ecg_reference.py'),
        'not_used_reason':'Official ECGEncoder is Conv2d; Topic step69 requires Conv1d.'}
    exclusive(ROOT/'src/models/ribeiro_official.py',(inv/'cava_Ribeiro_Support.py').read_bytes())
    exclusive(ROOT/'src/models/ribeiro_official.LICENSE',(inv/'cava_LICENSE').read_bytes())
    versions={'cava_commit':COMMIT,'symile_commit':SYMILE,'sources':records,
        'runtime_vendor_path':'src/models/ribeiro_official.py',
        'runtime_vendor_sha256':sha(ROOT/'src/models/ribeiro_official.py'),
        'reuse':'Unmodified CAVA Ribeiro_Support.py ResNet1d(n_classes=0); official PyTorch layers.',
        'adaptations':['Input (12,5000); sequence lengths [5000,1000,200,40,8] instead of 4096 schedule.',
            'Reshape returned features then temporal mean pooling and one mortality Linear head.',
            'Frozen hospital_expire_flag and train-only U08 weight, not long-term survival targets.',
            'Unified trainer/evaluator; AUPRC early stopping instead of source loss-based best selection.',
            'FP32 throughout for step69 zero-nonfinite-gradient gate; existing trainer AMP remains available.'],
        'license':'CAVA GPL-3.0 text retained; do not present reused backbone as locally authored.'}
    exclusive(inv/'ecg_source_versions.json',json.dumps(versions,indent=2).encode())
    if sha(ROOT/'02_cohort/cohort_index_v1.parquet')!=COHORT:raise RuntimeError('Cohort changed')
    spec=json.loads((ROOT/'05_configs/env-spec.json').read_text())
    envhash=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:8]
    if envhash!='978921a8':raise RuntimeError('Environment spec changed')
    cfg=dict(run_id='ecg_seed01',step=69,model='cava_ribeiro_resnet1d',seed=20260904,seed_label='seed01',
        input_shape=[12,5000],channels=[64,128,196,256,320],sequence_lengths=[5000,1000,200,40,8],
        kernel_size=17,n_blocks=5,dropout=.8,filter_mode='none',pooling='temporal_mean',
        initialization='official_PyTorch_random_initialization_no_pretrained_weights',
        optimizer='AdamW',learning_rate=.001,betas=[.9,.999],weight_decay=.01,
        scheduler='ReduceLROnPlateau',scheduler_factor=.1,scheduler_patience=10,scheduler_min_lr=1e-8,
        batch_size=32,num_workers=2,max_epochs=50,patience=15,min_epochs=5,min_delta=0.,
        amp=False,max_amp_skips_per_epoch=0,gradient_clip_norm=1.,
        pos_weight=json.loads((ROOT/'05_configs/class_balance_policy.json').read_text())['pos_weight'],
        weighted_sampler=False,selection_metric='validation_AUPRC',prediction_threshold=.5,
        evaluation_loss='unweighted_BCEWithLogits',test_access=False,cohort_sha256=COHORT,
        official_backbone_sha256=versions['runtime_vendor_sha256'],
        normalization_sha256=sha(ROOT/'03_processed/ecg/v1/ecg_normalization.json'),
        filter_config_sha256=sha(ROOT/'03_processed/ecg/v1/ecg_filter_config.yaml'),
        recipe_basis={'source':'CAVA GenericModel.py actual AdamW lr=1e-3, wd=.01, plateau patience10/factor.1; Ribeiro_Classifier.py kernels17, dropout.8, channels.',
            'local_choices':'Batch32 and FP32 for local memory/numeric budget; max50/early15 follow common U09 budget; U08 train class weight; GAP follows Topic_01_02.',
            'scope':'Adapted admission mortality baseline; not a reproduction of CAVA survival cohorts, labels, preprocessing or published scores.'})
    exclusive(ROOT/'05_configs/ecg_seed01.yaml',yaml.safe_dump(cfg,sort_keys=False).encode())
    variants=[
        dict(run_id='ecg_seed01',factor='initial',changes={}),
        dict(run_id='ecg_seed01_kernel9',factor='kernel_width',changes={'kernel_size':9}),
        dict(run_id='ecg_seed01_channels_half',factor='channel_width',changes={'channels':[32,64,98,128,160]}),
        dict(run_id='ecg_seed01_blocks4',factor='block_count',changes={'n_blocks':4,'channels':[64,128,196,256],'sequence_lengths':[5000,1000,200,40]}),
        dict(run_id='ecg_seed01_dropout05',factor='dropout',changes={'dropout':.5}),
        dict(run_id='ecg_seed01_bandpass',factor='optional_filter',changes={'filter_mode':'bandpass'})]
    plan=dict(scope='U09 steps69-70 ECG only',max_runs=6,seeds=[20260904],
        strategy='Initial plus five single-factor comparisons. Convolution width covers both kernel and channel width.',
        selection_splits=['train','validation'],test_evaluations=0,
        ordering=['validation_AUPRC descending','validation_AUROC descending','validation_Brier ascending','run_id ascending'],
        cohort_sha256=COHORT,base_config_sha256=sha(ROOT/'05_configs/ecg_seed01.yaml'),
        variants=variants,step70_launch_requires_step69_PASS=True,auto_advance_to_step71=False)
    exclusive(ROOT/'05_configs/ecg_model_selection_plan.json',json.dumps(plan,indent=2).encode())
    for v in variants[1:]:
        c={**cfg,**v['changes'],'run_id':v['run_id'],'step':70}
        exclusive(ROOT/'05_configs'/f"{v['run_id']}.yaml",yaml.safe_dump(c,sort_keys=False).encode())
    print(json.dumps({'official_backbone_sha256':versions['runtime_vendor_sha256'],'environment_spec_hash':envhash,'configuration_count':len(variants),'test_evaluations':0}))
if __name__=='__main__':main()

