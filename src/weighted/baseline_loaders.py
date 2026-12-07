"""Current R4 restored DrFuse loader; intentionally separate from locked model_bridge."""
import importlib.util
from pathlib import Path
import yaml
import model_bridge as b
import torch
REGISTRY=b.ROOT/'s05/preparation/CURRENT_BASELINE_IDENTITIES.json'

def load_restored_drfuse(seed,device='cuda'):
 identity=b.read(REGISTRY);entries=identity['models']['drfuse_restored'];rows=[x for x in entries if x['seed']==seed]
 b.check(len(rows)==1,'Restored DrFuse seed ambiguous');rec=rows[0]
 b.check(b.sha(rec['checkpoint'])==rec['checkpoint_sha256'] and b.sha(rec['config_path'])==rec['config_sha256'],'Restored checkpoint/config changed')
 src=identity['restored_drfuse_code'];b.check(b.sha(src['copy'])==src['sha256'] and b.sha(src['source'])==src['sha256'],'Restored DrFuse scientific source changed')
 spec=importlib.util.spec_from_file_location('restored_drfuse_scientific_classes',src['copy']);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 b.seed_all(seed);model=module.DrFuseStyle();state=torch.load(rec['checkpoint'],map_location='cpu',weights_only=False)
 cfg=yaml.safe_load(Path(rec['config_path']).read_text(encoding='utf-8-sig'));b.check(state['config']==cfg,'Restored checkpoint config mismatch')
 model.load_state_dict(state['model'],strict=True)
 return model.to(device=device,dtype=torch.float32).eval().requires_grad_(False),rec

def load_w2(seed,device='cuda'):
 from weighted_w2_common import BASE,fresh_model,verify_lock
 verify_lock(require_gate=True)
 p=BASE/'W2_ALL5_FROZEN.json';b.check(p.is_file(),'W2 five-seed fit has not frozen')
 b.check(b.sha(p)==p.with_suffix('.sha256').read_text().split()[0],'W2 freeze changed')
 entries=[x for x in b.read(p)['runs'] if x['seed']==seed];b.check(len(entries)==1,'W2 seed ambiguous');rec=entries[0]
 b.check(b.sha(rec['checkpoint'])==rec['best_checkpoint_sha256'],'W2 checkpoint changed')
 state=torch.load(rec['checkpoint'],map_location='cpu',weights_only=False);model,_=fresh_model(state['config'],device=device)
 model.load_state_dict(state['model'],strict=True)
 return model.eval().requires_grad_(False),rec