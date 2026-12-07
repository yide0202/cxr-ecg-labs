"""Three-modality CMF+LMT+SMD adaptation of pinned official MICCAI code.

No dataset, file of predictions, training loop, or optimizer update lives here.
Official MLP/EmptyToken/LinearClassifier/LPNorm/ContrastiveLoss bodies are loaded
unchanged by AST from the SHA-pinned vendor; unused diffusers imports are skipped.
Three inputs, seven views, 21 view pairs, and hidden=mean(input dimensions) are
explicit task adaptations, not claimed original two-modality hyperparameters.
"""
from pathlib import Path
from abc import abstractmethod
import ast
import copy
import hashlib
import itertools
import math
import typing
import torch
from torch import Tensor, nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'vendor/cmf'
OFFICIAL_COMMIT = '8040d96b2dec48cf8fc7d13b45e15af0d07952ed'
OFFICIAL_HASHES = {
    'networks/tnf.py': 'd34ba042d9c20b4ff281e058cb33d9f6ac216f3403f8f42abbef0cc1300cf78c',
    'losses/contrastive_loss.py': '839ace04f896d2b7649ae3295c72f8161506599624e7ffd8ccbb04888362226d',
}
MODALITIES = ('cxr', 'ecg', 'labs')
DIMS = {'cxr': 2048, 'ecg': 320, 'labs': 128}
COMBINATIONS = ('001', '010', '100', '011', '101', '110', '111')
VIEW_PAIRS = tuple(itertools.combinations(COMBINATIONS, 2))
HIDDEN_DIM = 832
PROJECTOR_DIM = 128
DROPOUT = 0.1
_FRAGMENT_METADATA = []


def verify_official_sources():
    actual = {}
    for name, expected in OFFICIAL_HASHES.items():
        path = VENDOR / name
        value = hashlib.sha256(path.read_bytes()).hexdigest()
        if value != expected:
            raise RuntimeError('Pinned official source changed: ' + str(path))
        actual[name] = value
    return actual


def _load_exact_official_definitions():
    verify_official_sources()
    namespace = dict(torch=torch, Tensor=Tensor, nn=nn, F=F, math=math,
                     abstractmethod=abstractmethod)
    namespace.update({name: getattr(typing, name) for name in
                      ('Optional', 'Union', 'Sequence', 'Literal')})
    requested = {
        'networks/tnf.py': {'_get_activation', 'MLP', 'SpecialToken', 'EmptyToken',
                            'LPNorm', 'LinearClassifier'},
        'losses/contrastive_loss.py': {'ContrastiveLoss'},
    }
    for relative, names in requested.items():
        path = VENDOR / relative
        text = path.read_text(encoding='utf-8')
        nodes = [node for node in ast.parse(text).body
                 if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
        if {node.name for node in nodes} != names:
            raise RuntimeError('Missing official class/function')
        for node in nodes:
            fragment = ast.get_source_segment(text, node)
            _FRAGMENT_METADATA.append(dict(file=relative, name=node.name,
                start_line=node.lineno, end_line=node.end_lineno,
                source_text_sha256=hashlib.sha256(fragment.encode('utf-8')).hexdigest()))
        # No rewriting of AST nodes: exact official function/class definitions.
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


_OFFICIAL = _load_exact_official_definitions()
OfficialMLP = _OFFICIAL['MLP']
OfficialEmptyToken = _OFFICIAL['EmptyToken']
OfficialLinearClassifier = _OFFICIAL['LinearClassifier']
OfficialContrastiveLoss = _OFFICIAL['ContrastiveLoss']


def official_source_metadata():
    return dict(commit=OFFICIAL_COMMIT, files=verify_official_sources(),
                exact_ast_fragments=copy.deepcopy(_FRAGMENT_METADATA),
                architecture_defaults='tnf.py:33-89,92-155,198-229,519-564,567-614',
                projector_128_default='historical 051a57591579433afa2fce3d828968a1898d4eb4 '
                    'xexperiments/core/models/ct_tabular_classification/tnf_contrast.py:76',
                shared_criterion='historical tnf_contrast.py:161-178,291-329,340-358',
                source_transfer='tnf.py:654-677: keep freshly initialized classification proj',
                adaptations=['3 modality-specific LayerNorms and learnable EmptyTokens',
                    'hidden=round((2048+320+128)/3)=832; two-modality mean generalized',
                    '7 nonempty views; SMD is the sum of 7 unweighted per-view BCE means',
                    'CMF averages 21 unordered pair BCE losses with gradients on both views',
                    'one shared trainable sigmoid contrastive scale/bias; no EMA or memory bank',
                    'standard PyTorch disease BCE avoids official custom BCE smoothing bug'])


class TriModalNeuralFusor(nn.Module):
    """Three-input extension of official NeuralFusor; official MLP is unchanged."""
    def __init__(self):
        super().__init__()
        self.norms = nn.ModuleDict({m: nn.LayerNorm(DIMS[m]) for m in MODALITIES})
        self.mlp = OfficialMLP(sum(DIMS.values()), HIDDEN_DIM, hidden_channels=None,
                              dropout=DROPOUT, mc_dropout=0., activation='relu')

    def forward(self, values):
        return self.mlp(torch.cat([self.norms[m](values[m]) for m in MODALITIES], dim=-1))


class CMFAdapter(nn.Module):
    """Fixed two-stage adapter; source clinical encoders never enter this graph.

    Stage 1 forward -> normalized [B,128]; stage 2 forward -> mortality logits[B].
    loss_terms(features, labels) evaluates all seven views using the same cases.
    The caller owns stage budgets, source feature access, seeds and checkpoints.
    """
    def __init__(self, stage='supervised'):
        super().__init__()
        if stage not in ('contrastive', 'supervised'):
            raise ValueError('stage must be contrastive or supervised')
        self.stage = stage
        self.empty_tokens = nn.ModuleDict({m: OfficialEmptyToken(DIMS[m], learnable=True)
                                          for m in MODALITIES})
        self.fuser = TriModalNeuralFusor()
        self.classifier = OfficialLinearClassifier(HIDDEN_DIM, 1, dropout=DROPOUT)
        if stage == 'contrastive':
            self.classifier.to_contrastive(PROJECTOR_DIM, mlp=True)
            self.criterion = OfficialContrastiveLoss(criterion='bce')
        # Supervised stage intentionally contains no projector or contrast criterion.
        self.loss_metadata = dict(stage=stage, view_codes=list(COMBINATIONS),
            per_example_views=7, unordered_view_pairs=21 if stage == 'contrastive' else 0,
            pair_reduction='mean' if stage == 'contrastive' else None,
            view_bce_reduction='sum_of_7_batch_means' if stage == 'supervised' else None,
            use_token_addition=False, learnable_empty_token=True,
            ema=False, memory_bank=False)

    def _safe_inputs(self, features, availability):
        if not isinstance(features, dict) or not all(m in features for m in MODALITIES):
            raise ValueError('features must contain cxr, ecg, labs')
        if (not isinstance(availability, Tensor) or availability.dtype != torch.bool
                or availability.ndim != 2 or availability.shape[1] != 3
                or len(availability) == 0 or not availability.any(dim=1).all()):
            raise ValueError('availability must be nonempty bool[B,3] without 000')
        batch = len(availability)
        safe = {}
        for index, modality in enumerate(MODALITIES):
            value = features[modality]
            if (not isinstance(value, Tensor) or value.shape != (batch, DIMS[modality])
                    or not value.is_floating_point() or value.device != availability.device
                    or value.dtype != next(self.parameters()).dtype
                    or value.device != next(self.parameters()).device):
                raise ValueError('Invalid frozen feature interface: ' + modality)
            empty = self.empty_tokens[modality](batch, 1).squeeze(1)
            # Replacement occurs before any normalization or learned projection.
            # torch.where excludes even NaN/Inf from missing source content.
            safe[modality] = torch.where(availability[:, index:index+1], value, empty)
            if not torch.isfinite(safe[modality]).all():
                raise ValueError('Nonfinite AVAILABLE feature: ' + modality)
        return safe

    def forward(self, features, availability):
        safe = self._safe_inputs(features, availability)
        result = self.classifier(self.fuser(safe))
        expected = (len(availability), PROJECTOR_DIM if self.stage == 'contrastive' else 1)
        if result.shape != expected or not torch.isfinite(result).all():
            raise RuntimeError('Invalid/nonfinite CMF output')
        return result if self.stage == 'contrastive' else result[:, 0]

    def all_views(self, features):
        reference = features['cxr']
        return {code: self(features, torch.tensor([b == '1' for b in code],
                    dtype=torch.bool, device=reference.device).expand(len(reference), -1))
                for code in COMBINATIONS}

    def loss_terms(self, features, labels):
        if (not isinstance(labels, Tensor) or labels.ndim != 1 or len(labels) == 0
                or len(labels) != len(features['cxr'])
                or labels.device != features['cxr'].device
                or labels.dtype != features['cxr'].dtype
                or not torch.isfinite(labels).all() or not ((labels == 0) | (labels == 1)).all()):
            raise ValueError('labels must be aligned finite binary float[B]')
        views = self.all_views(features)
        if self.stage == 'contrastive':
            pieces = {'pair_' + first + '_' + second:
                      self.criterion(views[first], views[second], label=labels)
                      for first, second in VIEW_PAIRS}
            objective = torch.stack(list(pieces.values())).mean()
            result = dict(total=objective, cmf=objective, **pieces)
        else:
            pieces = {'bce_' + code: F.binary_cross_entropy_with_logits(views[code], labels,
                                                                       reduction='mean')
                      for code in COMBINATIONS}
            objective = torch.stack(list(pieces.values())).sum()
            result = dict(total=objective, smd=objective, **pieces)
        if not all(value.ndim == 0 and torch.isfinite(value) for value in result.values()):
            raise RuntimeError('Nonfinite CMF/SMD loss component')
        return result

    def load_contrastive_state_dict(self, contrastive_state_dict):
        """Transfer fuser, EmptyTokens, and classifier LN; leave new class head intact."""
        if self.stage != 'supervised':
            raise ValueError('Transfer destination must be a fresh supervised-stage model')
        if (not isinstance(contrastive_state_dict, dict)
                or 'criterion.log_scale' not in contrastive_state_dict
                or 'classifier.proj.0.weight' not in contrastive_state_dict):
            raise ValueError('Expected stage-1 CMF model state_dict, not classifier checkpoint')
        current = self.state_dict()
        new_head = {name: value.clone() for name, value in current.items()
                    if name.startswith('classifier.proj.')}
        transfer = {}
        for name, value in current.items():
            if name.startswith('classifier.proj.'):
                continue
            if name not in contrastive_state_dict:
                raise ValueError('Missing shared stage-1 state: ' + name)
            old = contrastive_state_dict[name]
            if old.shape != value.shape or old.dtype != value.dtype or not torch.isfinite(old).all():
                raise ValueError('Invalid shared stage-1 state: ' + name)
            transfer[name] = old
        # Validate all shared state before mutating the new stage-2 model.
        current.update(transfer)
        self.load_state_dict(current, strict=True)
        if not all(torch.equal(self.state_dict()[name], value) for name, value in new_head.items()):
            raise RuntimeError('Fresh stage-2 classification head was overwritten')
        return dict(transferred_keys=sorted(transfer), fresh_classifier_keys=sorted(new_head),
                    excluded_stage1_keys=sorted(set(contrastive_state_dict) - set(transfer)),
                    projector_inherited=False, contrastive_scale_or_bias_inherited=False)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
