"""Resolve current manuscript baseline identities from provenance, never performance."""
import ast,json,hashlib,shutil
from pathlib import Path
import model_bridge as b
from weighted_w2_common import save_json
R=Path(r'C:\Users\bjyid\Documents\New project\Topic1_DrFuse_FlexMoE_原始机制恢复_20261128')
P=Path(r'C:\Users\bjyid\Desktop\Topic1投稿\Topic1_Information_Sciences_R4_20261129')
lock=R/'ALL_10_FITS_FROZEN.json';registered=b.read(lock)
b.check(b.sha(lock)==lock.with_suffix('.sha256').read_text().split()[0],'Restored model freeze hash mismatch')
source=R/'drfuse/src/u13_models.py';old=b.FORMAL/'src/u13_models.py'
def structure(path,name):return ast.dump(next(n for n in ast.parse(path.read_text(encoding='utf-8-sig')).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name),include_attributes=False)
b.check(structure(source,'DrFuseStyle')==structure(old,'DrFuseStyle'),'DrFuse forward architecture changed unexpectedly')
copy=b.ROOT/'code/source_snapshot/restored_drfuse_models.py'
if not copy.exists():shutil.copyfile(source,copy)
b.check(b.sha(copy)==b.sha(source),'Restored scientific code copy mismatch')
models={}
for name in ('drfuse_restored','flex_restored'):
 rows=[]
 for seed in b.SEEDS:
  rec=registered['models'][name]['seeds'][str(seed)];cp=Path(rec['checkpoint']);b.check(b.sha(cp)==rec['sha256'],'Restored checkpoint changed')
  cfg=cp.parent/('config.yaml' if name=='drfuse_restored' else 'config.json')
  if not cfg.exists():cfg=cp.parent/'config.yaml'
  b.check(b.sha(cfg)==rec['config_sha256'],'Restored actual config changed')
  rows.append({'seed':seed,'checkpoint':str(cp),'checkpoint_sha256':rec['sha256'],'config_path':str(cfg),'config_sha256':rec['config_sha256'],
    'prediction_path':str(R/f'evaluation/predictions/{name}/{seed}.parquet'),'prediction_manifest_path':str(R/f'evaluation/predictions/{name}/{seed}.json')})
 models[name]=rows
identity={'decision':'Use restored baseline identities cited in current R4, not historical mainline baseline weights','selection_basis':'manuscript mechanism text + aggregate-source mapping + frozen model IDs; no performance-based selection',
 'manuscript':str(P/'LaTeX_Source/appendix.tex'),'drfuse_mechanism_line':1069,'flex_mechanism_line':1074,
 'source_mapping':str(P/'Verification/round2_r4_numeric.json'),'source_mapping_lines':[252,259,266],
 'frozen_registry':str(lock),'frozen_registry_sha256':b.sha(lock),'models':models,
 'drfuse_architecture_ast_equals_original':True,'restored_drfuse_code':{'source':str(source),'copy':str(copy),'sha256':b.sha(source)},
 'flex_mechanism_source':str(R/'flex/src/fair_data.py'),'flex_change_contract':str(R/'flex/audit/change_contract.json'),
 'no_prediction_or_evaluation_value_loaded':True,'historical_mainline_remains_unchanged':True}
save_json(b.ROOT/'s05/preparation/CURRENT_BASELINE_IDENTITIES.json',identity)
print(json.dumps({'status':'IDENTITIES_VERIFIED','models':list(models),'registered_checkpoint_count':sum(map(len,models.values()))},ensure_ascii=False))