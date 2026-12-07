"""Training-only U10 comparison: unchanged model, inputs and evaluator.

Official PyTorch optimizers and plateau scheduler; original Trainer lifecycle.
The cache adapter avoids the legacy loader's full-cohort (including test) read.
It returns the exact existing cache bytes, labels, keys and sampling protocol.
"""
import hashlib
import math
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
from src.data.complete_feature_cache import cache_path, verify_cache
from src.data.tri_modal_dataset import derive_seed
from src.models.projection_heads import MODALITIES, RAW_DIMS
from src.training.trainer import Trainer, write_json
from src.utils.seed import make_generator, seed_worker

RECIPES = {
    'adam_bce': dict(optimizer='Adam', weight_decay=0.0, scheduler_metric='loss', scheduler_mode='min'),
    'adam_ap': dict(optimizer='Adam', weight_decay=0.0, scheduler_metric='AUPRC', scheduler_mode='max'),
    'adamw_ap': dict(optimizer='AdamW', weight_decay=0.01, scheduler_metric='AUPRC', scheduler_mode='max'),
}


class ExistingCacheDataset(Dataset):
    def __init__(self, config, sources, split):
        if split not in ('train', 'validation') or config['strategy'] != 'frozen':
            raise ValueError('Only frozen train/validation caches are allowed')
        manifest = verify_cache(config, sources)
        self.split, self.seed, self.epoch = split, config['seed'], 0
        with np.load(cache_path(config['seed_label']) / (split + '.npz'), allow_pickle=False) as data:
            self.features = {m: data[m] for m in MODALITIES}
            self.labels = data['labels']
            self.keys = data['sample_id_hash'].tolist()
        n = manifest['counts'][split]
        if len(self.keys) != n or len(set(self.keys)) != n or self.labels.shape != (n,):
            raise ValueError('Cache coverage error')
        if self.labels.dtype != np.int64 or not np.isin(self.labels, [0, 1]).all():
            raise ValueError('Invalid cached ground truth')
        for m, x in self.features.items():
            if x.shape != (n, RAW_DIMS[m]) or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError('Invalid unchanged cache: ' + m)

    def __len__(self): return len(self.keys)
    def set_epoch(self, epoch): self.epoch = int(epoch)
    def __getitem__(self, i):
        return {**{'feature_' + m: torch.from_numpy(self.features[m][i]) for m in MODALITIES},
                'label': torch.tensor(self.labels[i], dtype=torch.float32),
                # Existing U08 complete-input metadata only; not an attention mask.
                'availability_mask': torch.ones(3, dtype=torch.bool),
                'sample_id_hash': self.keys[i], 'split': self.split}


def make_loader(config, sources, split):
    dataset = ExistingCacheDataset(config, sources, split)
    sampler = (RandomSampler(dataset, replacement=False,
        generator=make_generator(derive_seed(dataset.seed, 0, 'shuffle', split)))
        if split == 'train' else SequentialSampler(dataset))
    return DataLoader(dataset, batch_size=config['batch_size'], sampler=sampler,
        num_workers=0, drop_last=False, worker_init_fn=seed_worker,
        generator=make_generator(derive_seed(dataset.seed, 0, 'workers', split)), pin_memory=True)


def optimizer_for(model, config):
    recipe = RECIPES[config['recipe']]
    if any(config[k] != v for k, v in recipe.items()):
        raise ValueError('Unregistered optimizer/scheduler configuration')
    encoder_ids = {id(p) for p in model.encoders.parameters()}
    # Same order and grouping as the original optimizer, no new decay exclusions.
    groups = [{'params': [p for p in model.parameters() if id(p) not in encoder_ids],
               'lr': config['learning_rate']}]
    for m, encoder in model.encoders.items():
        groups.append({'params': list(encoder.parameters()), 'lr': config['encoder_learning_rates'][m]})
    cls = torch.optim.Adam if config['optimizer'] == 'Adam' else torch.optim.AdamW
    optimizer = cls(groups, betas=tuple(config['betas']), weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
        mode=config['scheduler_mode'], factor=config['scheduler_factor'], patience=config['scheduler_patience'])
    return optimizer, scheduler


class ProtocolTrainer(Trainer):
    """Original fit loop, with explicitly selected scheduler input and extra logging."""
    def fit(self, train_loader, val_loader, evaluate, *, prepare_epoch=None, set_epoch=None):
        if self.start_epoch == 1 and (self.run_dir/'last.ckpt').exists():
            raise FileExistsError('Existing run requires explicit resume')
        for epoch in range(self.start_epoch, self.config['max_epochs'] + 1):
            started = time.perf_counter()
            if set_epoch: set_epoch(train_loader, epoch)
            training = self.train_epoch(train_loader, epoch, prepare_epoch)
            metrics, _ = evaluate(self.model, val_loader, self.device, self.amp)
            score = metrics.get('AUPRC')
            if score is None or not math.isfinite(score): raise ValueError('Validation AUPRC is undefined')
            improved = score > self.best + self.config.get('min_delta', 0.)
            if improved: self.best, self.best_epoch, self.bad_epochs = score, epoch, 0
            else: self.bad_epochs += 1
            monitor = metrics[self.config['scheduler_metric']]
            if not math.isfinite(monitor): raise ValueError('Nonfinite scheduler input')
            if self.scheduler: self.scheduler.step(monitor)
            row = dict(epoch=epoch, seconds=time.perf_counter()-started, **training,
                validation=metrics, learning_rates=[g['lr'] for g in self.optimizer.param_groups],
                trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                best_epoch=self.best_epoch, improved=improved,
                scheduler_metric=self.config['scheduler_metric'], scheduler_value=monitor)
            self.history.append(row)
            self.log('epoch_complete', **row)
            if improved: self.save('best.ckpt', epoch)
            self.save('last.ckpt', epoch)
            write_json(self.run_dir/'history.json', self.history)
            if epoch >= self.config.get('min_epochs', 1) and self.bad_epochs >= self.config['patience']:
                self.log('early_stopping', epoch=epoch, best_epoch=self.best_epoch)
                break
        state = torch.load(self.run_dir/'best.ckpt', map_location='cpu', weights_only=False)
        self.model.load_state_dict(state['model'])
        return self.history


def tensor_state_hash(state):
    h = hashlib.sha256()
    for name, value in state.items():
        x = value.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(x.dtype).encode()); h.update(str(tuple(x.shape)).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def reconcile_cache(predictions, dataset):
    expected = dict(zip(dataset.keys, dataset.labels.tolist()))
    if len(predictions) != len(expected) or predictions.sample_id_hash.duplicated().any():
        raise ValueError('Prediction coverage mismatch')
    actual = dict(zip(predictions.sample_id_hash, predictions.label.astype(int)))
    if expected != actual or set(predictions.split) != {dataset.split}:
        raise ValueError('Prediction key/label/split mismatch')
