"""Lock all five W2 configs and 250 row masks/orders before any W2 training."""
import json,sys,hashlib,time,platform
from pathlib import Path
import model_bridge as b
from weighted_w2_common import BASE,LOCKFILE,save_json,fresh_model
from modality_dropout import epoch_masks
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader

def main():
 b.check(not LOCKFILE.exists(),'Plan already locked; do not overwrite')
 inputs={};data={};configs=[];schedules=[];existing=0;checks=[]
 def pin(path):
  p=Path(path).resolve();inputs[str(p)]={'path':str(p),'sha256':b.sha(p)};return str(p)
 cohorts={s:pd.read_parquet(b.FORMAL/f'03_processed/{s}/cohort.parquet') for s in ('train','validation')}
 for s,n in [('train',5416),('validation',418)]:
  c=cohorts[s];b.check(len(c)==n and c.split.eq(s).all(),'Unexpected formal cohort')
  b.check(c.sample_id_hash.is_unique and c.hadm_id.is_unique,'Duplicate cohort admission')
 b.check(not set(cohorts['train'].subject_id)&set(cohorts['validation'].subject_id),'Train/validation patient overlap')
 for seed in b.SEEDS:
  label=f'seed{b.SEEDS.index(seed)+1:02}';bind=b.binding('w0',seed);basecfg=bind['config'];ip=Path(bind['checkpoint']).parent/'initialization.json';initial=b.read(ip);pin(ip)
  config={'task':'S05_W2','candidate_id':'weighted_available_full50','seed':seed,'seed_label':label,'formal_base_config':basecfg,
   'fresh_random_initialization':True,'fusion_checkpoint_loaded':False,'teacher_loaded':False,'consistency_loss':False,
   'mask_distribution':'full50','validation_combinations':list(b.COMBINATIONS),'selection':'macro7 AUPRC max, exact tie Brier min',
   'expected_formal_initial_state_sha256':initial['initial_state_sha256'],'expected_formal_checkpoint_sha256_reference_only':bind['checkpoint_sha256'],
   'no_supplementary_or_test_selection':True,'availability_rule':'missing after first projection zero, gate masked-softmax, missing final branch zero'}
  cfgpath=BASE/f'config/{label}.json';save_json(cfgpath,config,exclusive=True);configs.append({'path':str(cfgpath),'sha256':b.sha(cfgpath),'seed':seed})
  data[str(seed)]={}
  for split in ('train','validation'):
   cohortpath=b.FORMAL/f'03_processed/{split}/cohort.parquet';pin(cohortpath);features={}
   for m,role in zip(b.MODALITIES,('C2','E0','Labs')):
    folder=b.FORMAL/f'03_processed/features/{label}/{role}';manifest=b.read(folder/'manifest.json');pin(folder/'manifest.json')
    path=folder/f'{split}.npy';rec=manifest['splits'][split]
    b.check(b.sha(path)==rec['sha256'] and b.sha(cohortpath)==rec['cohort_sha256'],'Formal feature/cohort binding changed')
    x=np.load(path,mmap_mode='r',allow_pickle=False);b.check(x.shape==(len(cohorts[split]),b.DIMS[m]) and x.dtype==np.float32 and np.isfinite(x).all(),'Feature interface invalid');del x
    features[m]=pin(path)
   data[str(seed)][split]={'cohort':str(cohortpath),'features':features,'rows':len(cohorts[split])}
  model,initial_digest=fresh_model(config,device='cpu');model.train();torch.manual_seed(seed)
  features={m:torch.randn(7,d) for m,d in b.DIMS.items()};mask=torch.tensor([[c=='1' for c in code] for code in b.COMBINATIONS]);y=torch.tensor([0.,1.,0.,1.,0.,1.,0.])
  out=model(features,mask);loss=torch.nn.functional.binary_cross_entropy_with_logits(out,y);loss.backward()
  b.check(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad),'W2 random tensor gradient disconnected/nonfinite')
  checks.append({'seed':seed,'initialization_same_as_formal_weighted':True,'initial_digest':initial_digest,'all7_gradient_test':True,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'optimizer_steps':0});del model
  oldhist=b.read(b.FORMAL/f'06_runs/proposed_runs/proposed_{label}/history.json');oldorders={int(r['epoch']):r['order_sha256'] for r in oldhist}
  for epoch in range(1,51):
   mask,counts=epoch_masks(5416,seed,epoch,'full50');array=mask.numpy();old=b.FORMAL/f'04_masks/train/full50/{label}_epoch{epoch:03}.npy';matched=None
   if old.is_file():b.check(np.array_equal(np.load(old,allow_pickle=False),array),'Original full50 mask mismatch');pin(old);existing+=1;matched=True
   gen=torch.Generator().manual_seed(seed+epoch*100003);order=np.concatenate([q.numpy() for q in DataLoader(torch.arange(5416),batch_size=16,shuffle=True,generator=gen,num_workers=0,drop_last=False)]).astype(np.int64)
   orderhash=hashlib.sha256(order.tobytes()).hexdigest()
   if epoch in oldorders:b.check(orderhash==oldorders[epoch],'Original proposed DataLoader order mismatch')
   folder=BASE/f'masks/{label}';folder.mkdir(parents=True,exist_ok=True);mp=folder/f'epoch{epoch:03}.npy';op=folder/f'epoch{epoch:03}_order.npy'
   for path,values in ((mp,array),(op,order)):
    b.check(not path.exists(),'Do not overwrite planned schedule');np.save(path,values,allow_pickle=False)
   schedules.append({'seed':seed,'epoch':epoch,'counts':counts,'mask_path':str(mp),'mask_file_sha256':b.sha(mp),'mask_tensor_sha256':hashlib.sha256(array.tobytes()).hexdigest(),'order_path':str(op),'order_file_sha256':b.sha(op),'order_sha256':orderhash,'matched_existing_mask':matched,'matched_proposed_order':epoch in oldorders})
 b.check(existing==95,'Expected 95 prior full50 masks')
 codepaths=[b.ROOT/'code'/n for n in ['model_bridge.py','s05_w2_common.py','prepare_s05_w2.py','train_s05_w2.py','official_validation_metrics.py']]
 codepaths += [Path(x['copy']) for x in b.SOURCE_MANIFEST['copies']]
 for path in codepaths:compile(path.read_text(encoding='utf-8-sig'),str(path),'exec')
 plan={'schema':1,'status':'LOCKED_NOT_TRAINED','created':time.strftime('%Y-%m-%dT%H:%M:%S'),'planned_training_runs':5,'seeds':list(b.SEEDS),'maximum_epochs_per_seed':50,'no_hyperparameter_search':True,'teacher_used':False,'train5416_validation418_only':True,
  'required_gate':str(b.ROOT/'s07/S07_COMPLETE.json'),'gate_requires':{'status':['COMPLETE','PASS','PASS_COMPLETE'],'s04_s02_s03_complete':True},
  'configs':configs,'data':data,'input_files':list(inputs.values()),'code_files':[{'path':str(p),'sha256':b.sha(p)} for p in codepaths],'schedule':schedules,'existing_mask_matches':existing,'initialization_and_gradient_checks':checks,
  'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cuda':torch.version.cuda},'training_launched':False,'random_tensor_optimizer_steps':0,'evaluation_population_accessed':False}
 save_json(LOCKFILE,plan,exclusive=True);LOCKFILE.with_suffix('.sha256').write_text(b.sha(LOCKFILE)+'  '+LOCKFILE.name+'\n',encoding='ascii')
 print(json.dumps({'status':plan['status'],'planned_fits':5,'masks':len(schedules),'matched_original':existing,'lock':str(LOCKFILE)},ensure_ascii=False))
if __name__=='__main__':main()