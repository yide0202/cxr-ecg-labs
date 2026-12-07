"""U09/65. Modality-independent binary trainer using official PyTorch components.

Model contract: forward(batch: dict) -> raw logits of shape [B].
Validation callback returns (metrics, predictions), selection metric is AUPRC.
Lifecycle adapted from pytorch/tutorials transfer_learning_tutorial.py;
Adam/plateau recipe informed by the pinned MedFuse sources in inventory/u09.
No paper-specific architecture, optimizer, AMP or clipping is reimplemented.
"""
from pathlib import Path
import json, math, random, time
import numpy as np
import torch


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


class Trainer:
    def __init__(self, model, optimizer, config, run_dir, *, device='cuda', scheduler=None):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = dict(config)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.amp = bool(config.get('amp', True) and self.device.type == 'cuda')
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)
        self.criterion = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(float(config.get('pos_weight', 1)), device=self.device))
        self.best = -math.inf
        self.best_epoch = 0
        self.bad_epochs = 0
        self.history = []
        self.start_epoch = 1

    def log(self, event, **values):
        row = dict(event=event, time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **values)
        text = json.dumps(row, ensure_ascii=False, allow_nan=False)
        with (self.run_dir/'train.log').open('a', encoding='utf-8') as handle:
            handle.write(text+'\n')
        print(text, flush=True)

    def save(self, name, epoch):
        state = dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
            scaler=self.scaler.state_dict(), scheduler=self.scheduler.state_dict() if self.scheduler else None,
            epoch=epoch, best=self.best, best_epoch=self.best_epoch, bad_epochs=self.bad_epochs,
            history=self.history, config=self.config, python_rng=random.getstate(),
            numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else [])
        temp = self.run_dir/(name+'.tmp')
        torch.save(state, temp)
        temp.replace(self.run_dir/name)

    def resume(self, path):
        # Only load checkpoints produced locally by this trusted trainer.
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['config'] != self.config: raise ValueError('Resume configuration changed')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.scaler.load_state_dict(state['scaler'])
        if self.scheduler: self.scheduler.load_state_dict(state['scheduler'])
        self.best, self.best_epoch = state['best'], state['best_epoch']
        self.bad_epochs, self.history = state['bad_epochs'], state['history']
        self.start_epoch = state['epoch']+1
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        if self.device.type=='cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
        self.log('resume', completed_epoch=state['epoch'])

    def train_epoch(self, loader, epoch, prepare_epoch=None):
        self.model.train()
        if prepare_epoch: prepare_epoch(self.model, epoch)
        total, n, skipped, largest_grad = 0., 0, 0, 0.
        for number, batch in enumerate(loader, 1):
            if set(batch['split']) != {'train'}: raise ValueError('Non-training sample in optimization')
            batch = move_batch(batch, self.device)
            y = batch['label'].float().reshape(-1)
            if not torch.all((y==0)|(y==1)): raise ValueError('Nonbinary training label')
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
                logits = self.model(batch).reshape(-1)
                if logits.shape != y.shape: raise ValueError('Logit/label mismatch')
                loss = self.criterion(logits, y)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            # Unscale BEFORE official clipping, as required by PyTorch AMP examples.
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                float(self.config['gradient_clip_norm']), error_if_nonfinite=False)
            finite_grad = bool(torch.isfinite(norm))
            if not finite_grad and not self.amp: raise FloatingPointError('Nonfinite gradients')
            old_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer); self.scaler.update()
            if self.scaler.get_scale() < old_scale:
                skipped += 1
                self.log('amp_overflow_skipped', epoch=epoch, batch=number, scale=self.scaler.get_scale())
                if skipped > self.config.get('max_amp_skips_per_epoch', 5):
                    raise FloatingPointError('Repeated AMP overflow: stop for investigation')
            elif finite_grad: largest_grad = max(largest_grad, float(norm))
            total += float(loss.detach())*len(y); n += len(y)
            if number % 100 == 0: self.log('train_progress', epoch=epoch, batches=number, samples=n, loss=total/n)
        if n != len(loader.dataset): raise ValueError('Training epoch lost or duplicated samples')
        return dict(train_loss=total/n, train_samples=n, amp_skips=skipped, max_preclip_grad_norm=largest_grad)

    def fit(self, train_loader, val_loader, evaluate, *, prepare_epoch=None, set_epoch=None):
        if self.start_epoch==1 and (self.run_dir/'last.ckpt').exists():
            raise FileExistsError('Existing run requires explicit resume')
        for epoch in range(self.start_epoch, self.config['max_epochs']+1):
            started = time.perf_counter()
            if set_epoch: set_epoch(train_loader, epoch)
            training = self.train_epoch(train_loader, epoch, prepare_epoch)
            metrics, _ = evaluate(self.model, val_loader, self.device, self.amp)
            score = metrics.get('AUPRC')
            if score is None or not math.isfinite(score): raise ValueError('Validation AUPRC is undefined')
            improved = score > self.best + self.config.get('min_delta', 0.)
            if improved: self.best, self.best_epoch, self.bad_epochs = score, epoch, 0
            else: self.bad_epochs += 1
            if self.scheduler: self.scheduler.step(metrics['loss'])
            row = dict(epoch=epoch, seconds=time.perf_counter()-started, **training,
                validation=metrics, learning_rates=[g['lr'] for g in self.optimizer.param_groups],
                trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                best_epoch=self.best_epoch, improved=improved)
            self.history.append(row)
            self.log('epoch_complete', **row)
            if improved: self.save('best.ckpt', epoch)
            self.save('last.ckpt', epoch)
            write_json(self.run_dir/'history.json', self.history)
            if (epoch >= self.config.get('min_epochs', 1) and self.bad_epochs >= self.config['patience']):
                self.log('early_stopping', epoch=epoch, best_epoch=self.best_epoch); break
        state = torch.load(self.run_dir/'best.ckpt', map_location='cpu', weights_only=False)
        self.model.load_state_dict(state['model'])
        return self.history
