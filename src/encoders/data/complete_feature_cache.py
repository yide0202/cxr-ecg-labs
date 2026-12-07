"""U10 frozen-encoder acceleration, with real-key and source-hash verification.

No statistics are fitted. Only deterministic eval-mode encoder forward outputs
are cached; fine-tuning strategies are forbidden from consuming these caches.
"""
import json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
from src.data.features_checks import ROOT, digest, verify_lineage
from src.data.tri_modal_dataset import sample_hash, derive_seed
from src.data.dataloader_factory_temporal import make_dataloader
from src.models.projection_heads import MODALITIES, RAW_DIMS
from src.training.trainer import move_batch, write_json
from src.utils.seed import make_generator, seed_worker

def cache_path(seed_label):
    return ROOT / '03_processed/complete_features/v1_g3' / seed_label

def build_cache(model, config, encoder_sources, *, device='cuda'):
    out = cache_path(config['seed_label'])
    if out.exists():
        verify_cache(config, encoder_sources)
        return out
    out.mkdir(parents=True)
    cohort, sha = verify_lineage()
    if sha != config['cohort_sha256']: raise ValueError('Wrong cache cohort')
    model.eval()
    started = time.perf_counter()
    artifacts = {}
    for split in ('train', 'validation'):
        loader = make_dataloader(split, batch_size=config['batch_size'], num_workers=2,
            modalities=list(MODALITIES), seed=config['seed'], augment=False, drop_last=False)
        arrays = {m: [] for m in MODALITIES}; keys = []; labels = []
        with torch.inference_mode():
            for batch in loader:
                result = model.raw_features(move_batch(batch, device))
                for m in MODALITIES: arrays[m].append(result[m].float().cpu().numpy())
                keys.extend(batch['sample_id_hash']); labels.extend(batch['label'].int().tolist())
        current = cohort[cohort.split.eq(split)]
        expected = [sample_hash(s) for s in current.sample_id]
        if len(keys) != len(current) or len(set(keys)) != len(keys) or set(keys) != set(expected):
            raise ValueError('Feature-cache sample coverage mismatch')
        positions = {key: i for i, key in enumerate(keys)}
        order = np.array([positions[key] for key in expected])
        y = np.asarray(labels, dtype=np.int64)[order]
        if not np.array_equal(y, current.hospital_expire_flag.to_numpy()):
            raise ValueError('Feature-cache label mismatch')
        arrays = {m: np.concatenate(arrays[m])[order] for m in MODALITIES}
        for m, x in arrays.items():
            if x.shape != (len(current), RAW_DIMS[m]) or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError('Nonfinite or malformed feature cache')
        path = out / (split + '.npz')
        np.savez(path, **arrays, labels=y, sample_id_hash=np.array(expected))
        artifacts[path.name] = digest(path)
        print(json.dumps({'event': 'complete_feature_cache', 'split': split, 'rows': len(current)}), flush=True)
    write_json(out / 'manifest.json', {'status': 'COMPLETE', 'cohort_sha256': sha,
        'encoder_checkpoint_hashes': {m: encoder_sources[m]['checkpoint_sha256'] for m in MODALITIES},
        'seed_label': config['seed_label'], 'seed': config['seed'], 'source_sha256': digest(Path(__file__)),
        'eval_mode': True, 'dtype': 'float32', 'augmentation': False, 'fitted_statistics': False,
        'test_access': False, 'counts': {'train': 5416, 'validation': 418},
        'elapsed_seconds': time.perf_counter() - started, 'artifacts': artifacts})
    verify_cache(config, encoder_sources)
    return out

def verify_cache(config, encoder_sources):
    out = cache_path(config['seed_label'])
    manifest = json.loads((out / 'manifest.json').read_text())
    if manifest['status'] != 'COMPLETE' or manifest['cohort_sha256'] != config['cohort_sha256']:
        raise ValueError('Incomplete or stale feature cache')
    if manifest['encoder_checkpoint_hashes'] != {m: encoder_sources[m]['checkpoint_sha256'] for m in MODALITIES}:
        raise ValueError('Feature cache belongs to other encoders')
    if manifest['source_sha256'] != digest(Path(__file__)): raise ValueError('Cache implementation changed')
    for name, sha in manifest['artifacts'].items():
        if digest(out / name) != sha: raise ValueError('Feature cache bytes changed')
    return manifest

class CompleteFeatureDataset(Dataset):
    def __init__(self, config, encoder_sources, split):
        if config['strategy'] != 'frozen' or split not in ('train', 'validation'):
            raise ValueError('Feature cache is train/validation frozen-only')
        verify_cache(config, encoder_sources)
        cohort, self.cohort_sha256 = verify_lineage()
        self.cohort = cohort[cohort.split.eq(split)].reset_index(drop=True)
        self.split, self.seed, self.epoch = split, config['seed'], 0
        with np.load(cache_path(config['seed_label']) / (split + '.npz'), allow_pickle=False) as data:
            self.features = {m: data[m] for m in MODALITIES}
            self.labels = data['labels']; self.keys = data['sample_id_hash'].tolist()
        if self.keys != [sample_hash(s) for s in self.cohort.sample_id]: raise ValueError('Cached sample order changed')
        if not np.array_equal(self.labels, self.cohort.hospital_expire_flag.to_numpy()): raise ValueError('Cached GT changed')

    def __len__(self): return len(self.cohort)
    def set_epoch(self, epoch): self.epoch = int(epoch)
    def __getitem__(self, index):
        return {**{'feature_' + m: torch.from_numpy(self.features[m][index]) for m in MODALITIES},
            'label': torch.tensor(self.labels[index], dtype=torch.float32),
            'availability_mask': torch.ones(3, dtype=torch.bool),
            'sample_id_hash': self.keys[index], 'split': self.split}

def make_feature_loader(config, encoder_sources, split):
    dataset = CompleteFeatureDataset(config, encoder_sources, split)
    sampler = (RandomSampler(dataset, replacement=False,
        generator=make_generator(derive_seed(dataset.seed, 0, 'shuffle', split)))
        if split == 'train' else SequentialSampler(dataset))
    return DataLoader(dataset, batch_size=config['batch_size'], sampler=sampler,
        num_workers=0, drop_last=False, worker_init_fn=seed_worker,
        generator=make_generator(derive_seed(dataset.seed, 0, 'workers', split)), pin_memory=True)
