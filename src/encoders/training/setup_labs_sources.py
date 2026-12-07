"""Pin official MLP/focal sources and predeclare U09 Labs comparisons before training."""
from pathlib import Path
import ast,hashlib,inspect,json,math,shutil,urllib.request
import yaml
from torchvision.ops import sigmoid_focal_loss
from src.data.features_checks import ROOT
from src.training.ecg_filter_loader import digest

RTDL='e3ed46cac38568785289d8fa16b8cfa585bde27e'
VISION='7a9db90e9aadea3e3e1fec35969601167e9efd4f'
def write_once(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:raise FileExistsError('Existing artifact differs: '+str(path))
    else:
        with path.open('xb') as f:f.write(data)
def dump(path,obj):write_once(path,(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
def main():
    gate=json.loads((ROOT/'01_inventory/u09/step70_acceptance.json').read_text());assert gate['status']=='PASS'
    spec=json.loads((ROOT/'05_configs/env-spec.json').read_text())
    env_hash=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:8]
    assert env_hash=='978921a8'
    inv=ROOT/'01_inventory/u09/official_sources';inv.mkdir(exist_ok=True)
    urls={
      'rtdl_revisiting_models.py':f'https://raw.githubusercontent.com/yandex-research/rtdl-revisiting-models/{RTDL}/package/rtdl_revisiting_models.py',
      'rtdl_LICENSE':f'https://raw.githubusercontent.com/yandex-research/rtdl-revisiting-models/{RTDL}/LICENSE',
      'rtdl_package_README.md':f'https://raw.githubusercontent.com/yandex-research/rtdl-revisiting-models/{RTDL}/package/README.md',
      'rtdl_training_mlp.py':f'https://raw.githubusercontent.com/yandex-research/rtdl-revisiting-models/{RTDL}/bin/mlp.py',
      'rtdl_training_deep.py':f'https://raw.githubusercontent.com/yandex-research/rtdl-revisiting-models/{RTDL}/lib/deep.py',
      'torchvision_focal_pinned.py':f'https://raw.githubusercontent.com/pytorch/vision/{VISION}/torchvision/ops/focal_loss.py'}
    records={}
    for name,url in urls.items():
        request=urllib.request.Request(url,headers={'User-Agent':'Topic1-Reproduction'})
        data=urllib.request.urlopen(request,timeout=30).read();write_once(inv/name,data)
        records[name]=dict(url=url,sha256=digest(inv/name))
    runtime=Path(inspect.getsourcefile(sigmoid_focal_loss)).read_bytes()
    write_once(inv/'torchvision_focal_runtime.py',runtime)
    def focal_ast(data):
        return ast.dump(next(x for x in ast.parse(data).body if isinstance(x,ast.FunctionDef) and x.name=='sigmoid_focal_loss'),include_attributes=False)
    assert focal_ast(runtime)==focal_ast((inv/'torchvision_focal_pinned.py').read_bytes()),'Official/runtime focal function AST mismatch'
    write_once(ROOT/'src/models/rtdl_official.py',(inv/'rtdl_revisiting_models.py').read_bytes())
    write_once(ROOT/'src/models/rtdl_official.LICENSE',(inv/'rtdl_LICENSE').read_bytes())
    policy=json.loads((ROOT/'05_configs/class_balance_policy.json').read_text());weight=policy['pos_weight']
    c=dict(run_id='labs_seed01',step=71,model='official_rtdl_mlp',seed=20260904,seed_label='seed01',
      input_shape=[100],hidden_dim=128,hidden_layers=2,total_linear_layers=3,dropout=.1,
      optimizer='AdamW',learning_rate=.001,weight_decay=.01,betas=[.9,.999],
      scheduler='ReduceLROnPlateau',scheduler_factor=.1,scheduler_patience=10,scheduler_min_lr=1e-8,
      batch_size=128,num_workers=0,max_epochs=50,patience=15,min_epochs=5,min_delta=0.,
      amp=False,max_amp_skips_per_epoch=0,gradient_clip_norm=1.,
      loss='weighted_bce',pos_weight=weight,pos_weight_scheme='train_negative_over_positive',
      focal_alpha=policy['negative']/policy['fit_rows'],focal_gamma=2.,weighted_sampler=False,
      selection_metric='validation_AUPRC',prediction_threshold=.5,evaluation_loss='unweighted_BCEWithLogits',test_access=False,
      cohort_sha256=policy['cohort_sha256'],official_mlp_sha256=digest(ROOT/'src/models/rtdl_official.py'),
      labs_tensor_sha256=digest(ROOT/'03_processed/labs/v1/labs_features_v1.parquet'),
      labs_stats_sha256=digest(ROOT/'03_processed/labs/v1/stats.json'),
      focal_runtime_sha256=hashlib.sha256(runtime).hexdigest(),
      recipe_basis=dict(model='Official RTDL tabular MLP; 2 hidden blocks plus one output = three affine layers.',
        training='AdamW/BCE route in official RTDL code; lr .001 and wd .01, plateau and 50/15 budget inherited from local U09.',
        local_choices='100 frozen U07 inputs, 128 width, batch128/worker0, FP32 and train-only class weight; no RTDL dataset preprocessing or published-score reproduction.'))
    variants=[dict(run_id='labs_seed01',factor='initial',changes={}),
      dict(run_id='labs_seed01_width256',factor='hidden_dimension',changes={'hidden_dim':256}),
      dict(run_id='labs_seed01_layers2',factor='layer_count',changes={'hidden_layers':1,'total_linear_layers':2}),
      dict(run_id='labs_seed01_dropout03',factor='dropout',changes={'dropout':.3}),
      dict(run_id='labs_seed01_weight1',factor='class_weight',changes={'pos_weight':1.,'pos_weight_scheme':'none'}),
      dict(run_id='labs_seed01_weightsqrt',factor='class_weight',changes={'pos_weight':math.sqrt(weight),'pos_weight_scheme':'sqrt_train_ratio'}),
      dict(run_id='labs_seed01_focal',factor='optional_focal_loss',changes={'loss':'official_sigmoid_focal','pos_weight':1.,'pos_weight_scheme':'alpha_instead_of_pos_weight'})]
    for v in variants:
        cfg={**c,**v['changes'],'run_id':v['run_id'],'step':71 if v['factor']=='initial' else 72}
        write_once(ROOT/f"05_configs/{v['run_id']}.yaml",yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True).encode())
    plan=dict(scope='U09 steps71-72 Labs',max_runs=len(variants),seeds=[c['seed']],variants=variants,
      ordering=['validation_AUPRC descending','validation_Brier ascending','validation_AUROC descending','run_id ascending'],
      brier_review='Report Brier ranks, minimum-Brier alternative and Pareto status. AUPRC remains the protocol primary selector; disclose any calibration tradeoff.',
      test_evaluations=0,cohort_sha256=c['cohort_sha256'],base_config_sha256=digest(ROOT/'05_configs/labs_seed01.yaml'),
      step72_launch_requires_step71_PASS=True,auto_advance_to_step73=False)
    dump(ROOT/'05_configs/labs_model_selection_plan.json',plan)
    dump(inv/'labs_source_versions.json',dict(rtdl_commit=RTDL,vision_reference_commit=VISION,sources=records,
      runtime_vendor_sha256=c['official_mlp_sha256'],focal_runtime_sha256=c['focal_runtime_sha256'],focal_ast_matches_pinned_source=True,
      official_mlp_unmodified=True,environment='topic02_local@'+env_hash))
    print(json.dumps(dict(status='READY',configs=len(variants),plan_sha256=digest(ROOT/'05_configs/labs_model_selection_plan.json'),base_config_sha256=plan['base_config_sha256'],official_mlp_sha256=c['official_mlp_sha256']),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
