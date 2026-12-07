"""U11 combination/missingness glue using official NumPy PCG64.

Masks are availability (1 observed), ordered CXR/ECG/Labs. This module
never changes a source file or interprets within-Labs indicators as modalities.
"""
import hashlib, json
from pathlib import Path
import numpy as np
from src.data.tri_modal_dataset import derive_seed

MODALITIES=('cxr','ecg','labs')
COMBINATIONS=('001','010','100','011','101','110','111')

def validate_masks(masks):
    x=np.asarray(masks)
    if x.ndim!=2 or x.shape[1]!=3 or not np.isin(x,[0,1]).all() or not (x.sum(1)>=1).all():
        raise ValueError('Expected nonempty binary masks of shape N x 3')
    return x.astype(np.bool_,copy=True)

def validate_keys(keys):
    keys=list(keys)
    if not keys or len(keys)!=len(set(keys)) or any(not isinstance(k,str) or len(k)!=64 or any(c not in '0123456789abcdef' for c in k) for k in keys):
        raise ValueError('Expected unique nonempty SHA256 sample keys')
    return keys

def combination_masks(keys,combination,*,seed=20260904):
    keys=validate_keys(keys);derive_seed(seed,0,'u11_fixed_combination')
    if combination not in COMBINATIONS: raise ValueError('Unknown combination')
    return np.tile(np.array([int(c) for c in combination],dtype=np.bool_),(len(keys),1))

def seven_combinations(keys,*,seed=20260904):
    keys=validate_keys(keys)
    # Sample-major order: each sample has exactly the documented seven masks.
    mask=np.stack([combination_masks(keys,c,seed=seed) for c in COMBINATIONS],1).reshape(-1,3)
    return {'sample_id_hash':np.repeat(np.array(keys,dtype='U64'),7),
        'combination':np.tile(np.array(COMBINATIONS,dtype='U3'),len(keys)),
        'availability_mask':mask,'split':np.repeat('test',len(keys)*7)}

def missing_rate_masks(keys,rate,*,seed=20260904):
    keys=validate_keys(keys)
    if not isinstance(rate,(int,float)) or isinstance(rate,bool) or not np.isfinite(rate) or not 0<=rate<=1:
        raise ValueError('Rate must be in [0,1]')
    # Nearest integer, ties upward; rates refer to admissions with ANY absent modality.
    count=int(np.floor(len(keys)*rate+.5));canonical=sorted(keys)
    rng=np.random.Generator(np.random.PCG64(derive_seed(seed,0,'u11_rate_subject_order')))
    selected=set(np.asarray(canonical)[rng.permutation(len(keys))[:count]])
    result=np.ones((len(keys),3),dtype=np.bool_)
    # Across rate levels membership is nested; an already missing sample keeps its mask.
    for i,key in enumerate(keys):
        if key in selected:
            rg=np.random.Generator(np.random.PCG64(derive_seed(seed,0,'u11_rate_combination',key)))
            combination=COMBINATIONS[int(rg.integers(0,6))]
            result[i]=[int(c) for c in combination]
    return validate_masks(result)

def mask_digest(keys,masks):
    x=validate_masks(masks)
    if len(keys)!=len(x): raise ValueError('Mask/key length mismatch')
    h=hashlib.sha256(b'topic1.u11.mask.v1|cxr,ecg,labs\n')
    for key,row in zip(keys,x): h.update(key.encode('ascii')+b'|'+row.astype(np.uint8).tobytes()+b'\n')
    return h.hexdigest()

def read_mask_file(path):
    with np.load(path,allow_pickle=False) as z:
        keys=z['sample_id_hash'].astype(str).tolist();x=validate_masks(z['availability_mask'])
        combinations=z['combination'].astype(str).tolist()
        if len(keys)!=len(x) or len(keys)!=len(combinations) or set(z['split'].astype(str))!={'test'}:
            raise ValueError('Mask metadata mismatch')
        if any(c!=''.join(str(int(v)) for v in row) for c,row in zip(combinations,x)):
            raise ValueError('Combination/mask mismatch')
        if len(set(zip(keys,combinations)))!=len(keys): raise ValueError('Duplicate sample/combination')
        return keys,x,combinations

def load_frozen_masks(root,relative_path,*,expected_manifest_sha256):
    """Downstream read gate: external manifest hash required, no regeneration."""
    root=Path(root).resolve();manifest_path=root/'04_masks/mask_manifest_v1.json'
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=expected_manifest_sha256:
        raise ValueError('Frozen manifest changed')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest['status']!='FROZEN' or relative_path not in manifest['files']:
        raise ValueError('Unregistered mask')
    path=(root/relative_path).resolve()
    if not path.is_relative_to(root/'04_masks'): raise ValueError('Unsafe mask path')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['files'][relative_path]:
        raise ValueError('Frozen mask changed')
    if path.suffix!='.npz': raise ValueError('Use the frozen NPZ input; CSV is traceability companion')
    return read_mask_file(path)
