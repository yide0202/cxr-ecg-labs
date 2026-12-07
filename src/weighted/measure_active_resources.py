"""Manual S05 efficiency: fixed seed01, exact frozen implementations, no labels."""
from pathlib import Path
import sys,os,json,time,gc,threading,platform,subprocess
ROOT=Path(r'C:\Users\bjyid\Desktop\Topic1投稿\topic1_final')
sys.path.insert(0,str(ROOT/'code'))
from model_bridge import *
from baseline_loaders import load_restored_drfuse,load_w2
import pandas as pd,psutil
OUT=ROOT/'s05/efficiency'
SEED=20260904
METHODS=('our','separate','drfuse_restored','w2')
BATCHES=(1,16)
WARM=20;REPS=100
SHAPES={'cxr':(3,224,224),'ecg':(12,5000),'labs':(100,)}
def dump(p,obj):
 p=Path(p);check(not p.exists(),'No overwrite '+str(p));p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def sourcehashes():
 paths=[Path(__file__),ROOT/'code/model_bridge.py',ROOT/'code/baseline_loaders.py']
 return {str(p):sha(p) for p in paths}
def plan():
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'inference_weights').mkdir(exist_ok=True)
 rawmanifest=read(FORMAL/'03_processed/train/manifest.json')
 dump(OUT/'EFFICIENCY_PLAN_v2.json',dict(status='PRELOCKED_BEFORE_BENCHMARK',seed=SEED,
 methods=METHODS,masks=COMBINATIONS,batches=BATCHES,scopes=['fusion','available_encoders_plus_fusion'],
 warmup=WARM,timed_repetitions=REPS,measurements=4*7*2*2,precision='FP32',threads=4,
 inputs='first16 original train preprocessed records, no label loaded',shapes=SHAPES,
 inputs_manifest_sha256=sha(FORMAL/'03_processed/train/manifest.json'),
 raw_tensor_source_hashes=rawmanifest['files'] if 'files' in rawmanifest else rawmanifest,
 source_hashes=sourcehashes(),GPU_sync='before and after every measured forward',
 raw_file_IO_included=False,preprocessing_included=False,host_to_device_transfer_included=False,
 separate='only selected head forward; all seven heads counted once in library; source encoders shared once',
 encoder_unused_output_heads='removed only from benchmark copies; mathematically unused by embedding forward',
 memory='PyTorch CUDA peak allocated/reserved; process RSS sampled every1ms plus iteration boundaries, not system-wide',
 latency='host perf_counter_ns walltime, includes original validation guards and sigmoid, no graph compilation',
 no_training=True,no_selection=True,no_test_read=True,
 parameter_rule='active library excludes unused hard-mask NULL128; retained parameter total separately reported; actual state file retains NULL',
 official_reference='https://docs.pytorch.org/docs/2.15/generated/torch.cuda.synchronize.html',
 gate='S07_COMPLETE plus W2_ALL5_FROZEN; run alone on GPU after other inference/training complete'))
 print('EFFICIENCY_PLAN_LOCKED',flush=True)
def loadmethod(name,code):
 if name=='drfuse_restored':return load_restored_drfuse(SEED,device='cpu')
 if name=='w2':return load_w2(SEED,device='cpu')
 return load_fusion(name,SEED,code=code,device='cpu')
def export_state(model,path):
 state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
 check(not path.exists(),'weights export exists')
 torch.save(state,path)
 return dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,
 parameters=sum(p.numel() for n,p in model.named_parameters() if not (getattr(model,'cfg',{}).get('proposed',False) and getattr(model,'cfg',{}).get('missing_mode')=='hard' and n=='fusion.null_token')),
 retained_parameters=sum(p.numel() for p in model.parameters()),
 inactive_hard_NULL_parameters=sum(p.numel() for n,p in model.named_parameters() if getattr(model,'cfg',{}).get('proposed',False) and getattr(model,'cfg',{}).get('missing_mode')=='hard' and n=='fusion.null_token'),
 state_elements=sum(t.numel() for t in state.values()))
def measure(fn):
 process=psutil.Process();peak=[process.memory_info().rss];stop=threading.Event()
 def sample():
  while not stop.wait(.001):
   peak[0]=max(peak[0],process.memory_info().rss)
 for _ in range(WARM):fn()
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
 before_alloc=torch.cuda.memory_allocated();before_res=torch.cuda.memory_reserved()
 th=threading.Thread(target=sample,daemon=True);th.start();times=[]
 try:
  for k in range(REPS):
   torch.cuda.synchronize()
   t=time.perf_counter_ns();p=fn();torch.cuda.synchronize()
   times.append((time.perf_counter_ns()-t)/1e6)
   peak[0]=max(peak[0],process.memory_info().rss)
  check(torch.isfinite(p).all().item(),'nonfinite benchmark output')
 finally:stop.set();th.join()
 return np.array(times),dict(median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),
 mean_ms=float(np.mean(times)),cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
 cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),cuda_baseline_allocated_bytes=before_alloc,
 cuda_baseline_reserved_bytes=before_res,process_sampled_peak_RSS_bytes=peak[0],
 process_lifetime_peak_working_set_bytes=getattr(process.memory_info(),'peak_wset',None))
def run():
 gate=read(ROOT/'s07/S07_COMPLETE.json');check(gate['status'] in ('COMPLETE','PASS','PASS_COMPLETE'),'S07 incomplete')
 check((ROOT/'s05/W2_ALL5_FROZEN.json').exists(),'W2 not frozen')
 planobj=read(OUT/'EFFICIENCY_PLAN_v2.json')
 for p,h in planobj['source_hashes'].items():check(sha(p)==h,'Benchmark source changed '+p)
 check(not(OUT/'EFFICIENCY_COMPLETE.json').exists(),'Already complete')
 seed_all(SEED);check(torch.cuda.is_available(),'CUDA unavailable')
 gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
 dump(OUT/'RUN_START.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
 cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0),
 platform=platform.platform(),current_process=os.getpid(),compute_process_snapshot=gpu,
 plan_sha256=sha(OUT/'EFFICIENCY_PLAN_v2.json'),S07_gate_sha256=sha(ROOT/'s07/S07_COMPLETE.json'),
 W2_lock_sha256=sha(ROOT/'s05/W2_ALL5_FROZEN.json')))
 # Read ONLY16 approved train tensors. No cohort/label file or evaluation input is opened.
 arrays={}
 for m in MODALITIES:
  path=FORMAL/'03_processed/train'/f'{m}.npy'
  a=np.load(path,mmap_mode='r',allow_pickle=False);check(a.shape==(5416,*SHAPES[m]) and a.dtype==np.float32,'train raw shape')
  arrays[m]=np.array(a[:16],copy=True);check(np.isfinite(arrays[m]).all(),'bad source tensor')
  np.save(OUT/f'benchmark_input_{m}.npy',arrays[m],allow_pickle=False)
  del a
 enc={};encbind={};encfiles={};encdig={}
 for m in MODALITIES:
  enc[m],encbind[m]=load_encoder(m,SEED,device='cpu')
  # output_head is never used by SourceEncoder.forward; removing it only changes copied object/library count.
  del enc[m].output_head
  encfiles[m]=export_state(enc[m],OUT/'inference_weights'/f'encoder_{m}.pt')
  encdig[m]=frozen_digest(enc[m])
 rows=[];traces=[];libraries=[];checks=[]
 with torch.inference_mode():
  for method in METHODS:
   models={};bindings={};exports={}
   keys=COMBINATIONS if method=='separate' else ('shared',)
   for key in keys:
    models[key],bindings[key]=loadmethod(method,key if method=='separate' else None)
    exports[key]=export_state(models[key],OUT/'inference_weights'/f'{method}_{key}.pt')
   fparam=sum(e['parameters'] for e in exports.values());ep=sum(e['parameters'] for e in encfiles.values())
   libraries.append(dict(method=method,seed=SEED,fusion_checkpoints=len(models),fusion_parameters=fparam,
    fusion_retained_parameters=sum(e['retained_parameters'] for e in exports.values()),
    inactive_hard_NULL_parameters=sum(e['inactive_hard_NULL_parameters'] for e in exports.values()),
    retained_library_parameters=ep+sum(e['retained_parameters'] for e in exports.values()),
    shared_encoder_parameters=ep,total_library_parameters=ep+fparam,
    fusion_weights_bytes=sum(e['bytes'] for e in exports.values()),
    shared_encoder_weights_bytes=sum(e['bytes'] for e in encfiles.values()),
    total_inference_weights_bytes=sum(e['bytes'] for e in exports.values())+sum(e['bytes'] for e in encfiles.values()),
    unused_encoder_classifier_heads_excluded=True,hard_NULL128_excluded_from_active_but_retained_in_weight_file=True,teacher_optimizer_excluded=True))
   dig={k:frozen_digest(v) for k,v in models.items()}
   for code in COMBINATIONS:
    active=[m for j,m in enumerate(MODALITIES) if code[j]=='1'];key=code if method=='separate' else 'shared'
    f=models[key].cuda()
    for m in active:enc[m].cuda()
    for bs in BATCHES:
     raw={m:torch.from_numpy(arrays[m][:bs]).cuda() for m in active}
     mask=torch.tensor([[x=='1' for x in code]]*bs,device='cuda')
     features={m:enc[m](raw[m]) if m in active else torch.zeros(bs,DIMS[m],device='cuda') for m in MODALITIES}
     def fusion_call():return torch.sigmoid(f(features,mask))
     def end_call():
      z={m:enc[m](raw[m]) if m in active else torch.zeros(bs,DIMS[m],device='cuda') for m in MODALITIES}
      return torch.sigmoid(f(z,mask))
     err=float((fusion_call()-end_call()).abs().max().item())
     check(err<=1e-6,'fusion/end output mismatch')
     checks.append(dict(method=method,mask=code,batch=bs,fusion_vs_end_max_abs=err,atol=1e-6))
     for scope,fn in [('fusion',fusion_call),('available_encoders_plus_fusion',end_call)]:
      times,stats=measure(fn)
      row=dict(method=method,seed=SEED,mask=code,batch=bs,scope=scope,**stats)
      rows.append(row);traces.extend([dict(method=method,seed=SEED,mask=code,batch=bs,scope=scope,repeat=i+1,ms=t) for i,t in enumerate(times)])
      print('EFFICIENCY',method,code,bs,scope,round(stats['median_ms'],3),flush=True)
     del features,raw,mask
    f.cpu()
    for m in active:enc[m].cpu()
    del f;gc.collect();torch.cuda.empty_cache()
   for k,v in models.items():check(frozen_digest(v)==dig[k],'Fusion mutated')
   del models;gc.collect()
  for m in MODALITIES:check(frozen_digest(enc[m])==encdig[m],'Encoder mutated')
 pd.DataFrame(rows).to_csv(OUT/'Table_A36_latency_memory.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(traces).to_csv(OUT/'timing_all_repeats.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(libraries).to_csv(OUT/'Table_A36_model_library.csv',index=False,encoding='utf-8-sig')
 dump(OUT/'FUNCTIONAL_CHECKS.json',dict(status='PASS',checks=checks,encoders_unchanged=True,fusions_unchanged=True))
 dump(OUT/'WEIGHT_SOURCES.json',dict(encoders=encbind,encoder_exports=encfiles))
 # All source checksums rechecked. New inference-only copies are not replacements.
 for p,h in planobj['source_hashes'].items():check(sha(p)==h,'Source changed')
 dump(OUT/'EFFICIENCY_COMPLETE.json',dict(status='COMPLETE',measured_settings=len(rows),timed_forwards=len(traces),
 warmup_forwards=len(rows)*WARM,seed=SEED,all_models_eval_FP32=True,source_unchanged=True,
 benchmarks_use_train_inputs_only=True,labels_read=False,internal_test_read=False,
 results={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}))
 print('EFFICIENCY_COMPLETE',flush=True)
if __name__=='__main__':
 if '--plan' in sys.argv:plan()
 else:run()

