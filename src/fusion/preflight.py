"""One bounded deterministic kernel/shape/mask preflight, never a candidate fit."""
from runtime import *
import platform,subprocess,ast

def run():
    import torch,torchvision,numpy,pandas,scipy,sklearn,pyarrow
    from experiment_spec import configs
    sys.path.insert(0,str(ROOT/'tests'))
    from test_masked_attention import check_models
    from modality_dropout import epoch_masks
    from consistency_loss import consistency_loss
    from cache_integrity import raw_cache
    registry=read(ROOT/'01_inventory/input_registry.json')
    environment=dict(python=platform.python_version(),python_executable=sys.executable,
        torch=torch.__version__,torchvision=torchvision.__version__,numpy=numpy.__version__,
        pandas=pandas.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pyarrow=pyarrow.__version__,
        cuda=torch.version.cuda,source_env_spec_sha256=sha(MAIN/'05_configs/env-spec.json'),
        source_package_lock_sha256=sha(MAIN/'requirements.lock'),environment_changed=False,
        gpu_query=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total','--format=csv,noheader'],text=True).strip())
    install_guard(registry['allowed_main_reads']);verify_protected();verify_u11()
    check(torch.cuda.is_available(),'CUDA unavailable')
    for split in ['train','validation']:raw_cache(split)
    check(read(ROOT/'01_inventory/data_acceptance.json')['status']=='PASS','Data gate not passed')
    catalog=configs();check(len(catalog)==25,'Fixed run count')
    ignored={'candidate_id','run_id','run_relpath','lambda_cons'}
    for seed in SEEDS:
        pair=[c for c in catalog if c['proposed'] and c['seed']==seed]
        check(len(pair)==2 and {c['lambda_cons'] for c in pair}=={0.,.1},'Ablation pair incomplete')
        check({k:v for k,v in pair[0].items() if k not in ignored}=={k:v for k,v in pair[1].items() if k not in ignored},'Ablation has extra scientific differences')
    witness=[]
    for _ in range(2):
        seed_all(SEEDS[0]);x=torch.randn(64,64,device='cuda',requires_grad=True)
        y=x@x.T;loss=y.square().mean();loss.backward();torch.cuda.synchronize()
        check(torch.isfinite(y).all().item() and torch.isfinite(x.grad).all().item(),'Kernel witness nonfinite')
        witness.append(hashlib.sha256(y.detach().cpu().numpy().tobytes()+x.grad.cpu().numpy().tobytes()).hexdigest())
    check(witness[0]==witness[1],'Seeded kernel witness not reproducible')
    model_checks=check_models()
    a,counts=epoch_masks(5416,SEEDS[0],1,'full50');b,_=epoch_masks(5416,SEEDS[0],1,'full50')
    check(torch.equal(a,b) and int(a.all(1).sum())==2708,'Training dropout exact allocation/determinism')
    check(a.dtype==torch.bool and a.any(1).all().item(),'Invalid dropout mask')
    for split in ['test','testing','TEST']:
        try:split_check(split)
        except ValueError:pass
        else:raise RuntimeError('Test split guard failed')
    for p in (ROOT/'src').glob('*.py'):ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
    result=dict(status='PASS',evaluation_type='synthetic_proxy_unit_checks_only',not_performance_evidence=True,
        witness_sha256=witness[0],kernel_repeat_equal=True,model_checks=model_checks,
        dropout_counts=counts,ablation_only_lambda_diff=True,test_guard_denied=True,
        test_data_read=False,train_rows=5416,validation_rows=418,source_encoders_unchanged=True,
        gpu_peak_bytes=torch.cuda.max_memory_allocated(),time=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    json_write('01_inventory/environment.json',environment)
    json_write('01_inventory/preflight.json',result)
    verify_protected();verify_u11();print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':run()
