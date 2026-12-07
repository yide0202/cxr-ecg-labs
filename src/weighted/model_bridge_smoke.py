"""Random tensors only. No clinical input, labels, predictions, or performance evaluation."""
import json,sys,time
from pathlib import Path
import model_bridge as b
import torch
result={'scope':'engineering random tensor tests only; no training or clinical evaluation','started':time.strftime('%Y-%m-%d %H:%M:%S'),'device':'cuda' if torch.cuda.is_available() else 'cpu','checks':[],'bindings':[]}
device=result['device']
def record(name,**kwargs):result['checks'].append(dict(check=name,**kwargs))
try:
 b.seed_all(20260904)
 features={m:torch.randn(4,d,device=device) for m,d in b.DIMS.items()}
 full=torch.ones(4,3,dtype=torch.bool,device=device)
 for seed in b.SEEDS:
  model,bind=b.load_fusion('proposed',seed,device=device);result['bindings'].append(bind)
  digest=b.frozen_digest(model)
  with torch.inference_mode():
   for code in b.COMBINATIONS:
    mask=torch.tensor([c=='1' for c in code],dtype=torch.bool,device=device).expand(4,-1)
    logits=model(features,mask)
    assert logits.shape==(4,) and torch.isfinite(logits).all()
  assert digest==b.frozen_digest(model) and not any(p.requires_grad for p in model.parameters())
  record('proposed_all7',seed=seed,passed=True,digest=digest)
  del model
  w0,bind0=b.load_fusion('w0',seed,device=device);w1,bind1=b.load_fusion('w1',seed,device=device)
  result['bindings'].extend([bind0,bind1]);h0=b.frozen_digest(w0);h1=b.frozen_digest(w1)
  max_invariance=0.
  with torch.inference_mode():
   error=(w0(features,full)-w1(features,full)).abs().max().item()
   assert error<=1e-6
   for code in b.COMBINATIONS:
    mask=torch.tensor([c=='1' for c in code],dtype=torch.bool,device=device).expand(4,-1)
    original=w1(features,mask);weights=w1.last_weights.clone()
    perturbed={m:features[m].clone() if code[i]=='1' else torch.full_like(features[m],float('nan')) for i,m in enumerate(b.MODALITIES)}
    altered=w1(perturbed,mask)
    inv=(original-altered).abs().max().item();max_invariance=max(inv,max_invariance)
    assert inv==0. and torch.isfinite(original).all()
    assert torch.all(weights[~mask]==0) and torch.all(weights>=0)
    assert torch.allclose(weights.sum(1),torch.ones(4,device=device),atol=1e-6,rtol=0)
    if code.count('1')==1:assert torch.all(weights[mask]==1)
  assert h0==b.frozen_digest(w0) and h1==b.frozen_digest(w1)
  record('weighted_w1',seed=seed,full_logit_max_abs_error=error,masked_nan_invariance_max_abs_error=max_invariance,atol=1e-6,passed=True)
  del w0,w1
 for method in ('without_consistency','drfuse','medfuse'):
  model,bind=b.load_fusion(method,b.SEEDS[0],device=device);result['bindings'].append(bind);before=b.frozen_digest(model)
  with torch.inference_mode():
   for code in b.COMBINATIONS:
    mask=torch.tensor([c=='1' for c in code],dtype=torch.bool,device=device).expand(4,-1)
    output=model(features,mask)
    assert output.shape==(4,) and torch.isfinite(output).all()
  assert before==b.frozen_digest(model);record('baseline_interface',method=method,passed=True)
  del model
 for code in b.COMBINATIONS:
  model,bind=b.load_fusion('separate',b.SEEDS[0],code,device=device);result['bindings'].append(bind)
  mask=torch.tensor([c=='1' for c in code],dtype=torch.bool,device=device).expand(4,-1)
  with torch.inference_mode():output=model(features,mask)
  assert output.shape==(4,) and torch.isfinite(output).all();record('separate_interface',code=code,passed=True)
  del model
 raw_shapes={'cxr':(1,3,224,224),'ecg':(1,12,5000),'labs':(1,100)}
 for m,shape in raw_shapes.items():
  encoder,bind=b.load_encoder(m,b.SEEDS[0],device=device);result['bindings'].append(bind);before=b.frozen_digest(encoder)
  with torch.inference_mode():output=encoder(torch.randn(shape,device=device))
  assert output.shape==(1,b.DIMS[m]) and torch.isfinite(output).all()
  assert before==b.frozen_digest(encoder) and not any(p.requires_grad for p in encoder.parameters())
  record('encoder_interface',modality=m,input_shape=shape,output_shape=list(output.shape),passed=True)
  del encoder
 result['status']='PASS_ENGINEERING_ONLY'
except Exception as exc:
 result['status']='FAIL_ENGINEERING_ONLY';result['exception']=repr(exc)
 raise
finally:
 result['finished']=time.strftime('%Y-%m-%d %H:%M:%S');result['bridge_sha256']=b.sha(__file__.replace('model_bridge_smoke.py','model_bridge.py'));result['source_manifest']=b.SOURCE_MANIFEST
 dest=b.ROOT/'s05/preparation/model_bridge_smoke.json';dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'status':result['status'],'checks':len(result['checks']),'output':str(dest)},ensure_ascii=False),flush=True)