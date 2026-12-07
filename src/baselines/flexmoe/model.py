"""Flex-MoE adapted: pinned author classes, official single-device reference backend.

No encoder, clinical input, trainer, checkpoint, or test data is loaded here.

Only the interface/task is adapted: three frozen vectors, binary BCE, formal

whole-modality masks. The author curriculum is NOT implemented in this adapter.

The runner sorts by available-modality count for epochs 1-5 and shuffles thereafter.

"""

from __future__ import annotations

import ast

import hashlib

import math

from itertools import combinations

from pathlib import Path

import numpy as np

import torch

from torch import nn

from torch.nn import functional as F

from torch.distributions.normal import Normal

from backend import ReferenceFMoETransformerMLP

ROOT = Path(__file__).resolve().parent

FLEX_COMMIT = '21688077488e58c1a634ca7122cffdb28cae3bc9'

FASTMOE_COMMIT = '55af4f98eee087cf5b3aac34318abf80c3bcbafd'

SOURCE_SHA256 = {

    'vendor/Flex-MoE/models.py': 'b48603d90347c5a635bd89910f449bade169d10fc6d56fa9948f02190fe6c32a',

    'vendor/Flex-MoE/moe_module.py': '91356e2762b86959d744ae6027ab6954ff60e535b64bce88f43de0e9e716772a',

    'vendor/Flex-MoE/data.py': '0868fdf7ea3e89b9be696b83db51c0ec190fb58b4f8ec55421c793e68d75e510',

    'vendor/Flex-MoE/main.py': '3bf4aee4f73bdb1b15117ad5c743bbc146b9f3ec9f30d5f93411368eaf812cfa',

    'vendor/fastmoe/fmoe/gates/base_gate.py': '03c480999f1907b49bc1de10ac22117f6caf72a8623a6636c5011a0875b13f8f',

    'vendor/fastmoe/fmoe/gates/noisy_gate.py': '3a175ebf7e137cb446a2240eef2228ef30e90d4abb39dde6865af8463d8673ad',

}

OFFICIAL_AST_EVIDENCE = {}

def _load_official(relative, names):

    path = ROOT / relative

    raw = path.read_bytes()

    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256[relative]:

        raise RuntimeError('Pinned official source changed: ' + relative)

    tree = ast.parse(raw.decode('utf-8-sig'), filename=str(path))

    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]

    if {n.name for n in nodes} != set(names):

        raise RuntimeError('Official declarations missing: ' + relative)

    for node in nodes:

        OFFICIAL_AST_EVIDENCE[node.name] = {

            'source': relative, 'line': node.lineno, 'end_line': node.end_lineno,

            'ast_sha256': hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest(),

            'modified': False,

        }

    # Imports and all data/training top-level statements are excluded. The

    # selected author declarations themselves are compiled without AST changes.

    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), globals())

_load_official('vendor/fastmoe/fmoe/gates/base_gate.py', ['BaseGate'])

_load_official('vendor/fastmoe/fmoe/gates/noisy_gate.py', ['NoisyGate'])

_load_official('vendor/Flex-MoE/moe_module.py', ['AddtionalNoisyGate'])

_load_official('vendor/Flex-MoE/data.py', ['get_modality_combinations'])

def FMoETransformerMLP(**kwargs):

    """Backend substitution only; the caller and original gate are unchanged."""

    return ReferenceFMoETransformerMLP(gate=AddtionalNoisyGate, **kwargs)

_load_official('vendor/Flex-MoE/models.py',

               ['FlexMoE', 'MLP', 'PatchEmbeddings', 'TransformerEncoderLayer', 'Attention'])

MODALITIES = ('cxr', 'ecg', 'labs')

INPUT_DIMS = {'cxr': 2048, 'ecg': 320, 'labs': 128}

FIXED_CONFIG = {

    'hidden_dim': 128, 'num_patches': 16, 'num_experts': 16, 'top_k': 4,

    'num_routers': 1, 'num_layers_fus': 1, 'num_layers_pred': 1,

    'num_heads': 4, 'dropout': 0.5, 'gate_loss_weight': 0.01,

    'input_dims': INPUT_DIMS, 'output_dim': 1,

}

# This is the ACTUAL data.py descending-cardinality mapping, not the unused

# ascending-cardinality FlexMoE.assign_expert helper.

_OFFICIAL_COMBINATIONS = get_modality_combinations(('C', 'E', 'L'))

COMBINATION_MAP = {

    ''.join('1' if c in present else '0' for c in ('C', 'E', 'L')): index

    for present, index in _OFFICIAL_COMBINATIONS.items()

}

assert COMBINATION_MAP == {'111': 0, '110': 1, '101': 2, '011': 3, '100': 4, '010': 5, '001': 6}

class FlexAdapter(nn.Module):

    """Three-vector shared fusion model; every nonempty mask uses one checkpoint."""

    def __init__(self, config=None):

        super().__init__()

        supplied = {} if config is None else dict(config)

        unknown = set(supplied) - set(FIXED_CONFIG)

        if unknown:

            raise ValueError('Unknown adapter configuration keys: ' + repr(sorted(unknown)))

        for key, value in supplied.items():

            if value != FIXED_CONFIG[key]:

                raise ValueError(f'Fixed adapter configuration cannot change: {key}')

        self.adapter_config = dict(FIXED_CONFIG)

        # As in official load_data -> fusion construction -> missing bank order.

        self.encoders = nn.ModuleDict({m: PatchEmbeddings(INPUT_DIMS[m], 16, 128) for m in MODALITIES})

        self.fusion = FlexMoE(

            num_modalities=3, full_modality_index=0, num_patches=16,

            hidden_dim=128, output_dim=1, num_layers=1, num_layers_pred=1,

            num_experts=16, num_routers=1, top_k=4, num_heads=4, dropout=0.5,

        )

        self.missing_bank = nn.Parameter(torch.randn(7, 3, 16, 128, dtype=torch.float32))

        table = torch.full((8,), -1, dtype=torch.long)

        for bitmask, index in COMBINATION_MAP.items():

            table[int(bitmask, 2)] = index

        self.register_buffer('combination_lookup', table, persistent=True)

        self._last_router_loss = None

        self.last_logits = None

        self.last_loss_metadata = {}

        self.last_forward_metadata = {}

    def _validate(self, features, availability):

        if not isinstance(availability, torch.Tensor) or availability.dtype != torch.bool:

            raise TypeError('availability must be a bool tensor [B,3]')

        if availability.ndim != 2 or availability.shape[1] != 3 or availability.shape[0] < 1:

            raise ValueError('availability shape must be nonempty [B,3]')

        if not bool(availability.any(dim=1).all()):

            raise ValueError('000 is forbidden')

        if set(features) != set(MODALITIES):

            raise ValueError('Exactly cxr/ecg/labs frozen features are required')

        if availability.device != self.missing_bank.device:

            raise ValueError('Mask/model device mismatch')

        for i, m in enumerate(MODALITIES):

            x = features[m]

            if x.shape != (len(availability), INPUT_DIMS[m]):

                raise ValueError(f'{m}: expected [B,{INPUT_DIMS[m]}]')

            if x.dtype != torch.float32 or x.device != availability.device:

                raise ValueError('Features must be FP32 on the model device')

            # Deliberately do not inspect or encode missing raw values. NaN/Inf

            # sentinels in missing rows cannot enter either prediction or loss.

            if not bool(torch.isfinite(x[availability[:, i]]).all()):

                raise ValueError(f'{m}: available feature contains NaN/Inf')

    def _gates(self):

        for module in self.fusion.modules():

            if hasattr(module, 'all_gates'):

                yield from module.all_gates.values()

    def forward(self, features, availability):

        self._validate(features, availability)

        for gate in self._gates():

            if gate.loss is not None:

                raise RuntimeError('Previous gate loss was not consumed')

            # Official bookkeeping has an append-only debug index list. Clearing

            # it between batches changes no routing/loss/RNG/parameter values.

            gate.topk_logits = []

            gate.indicates = None

        code = (availability.long() * availability.new_tensor([4, 2, 1], dtype=torch.long)).sum(dim=-1)

        indices = self.combination_lookup[code]

        encoded = []

        patch_rows = {}

        for i, m in enumerate(MODALITIES):

            visible = availability[:, i]

            x = features[m]

            out = x.new_zeros((x.shape[0], 16, 128))

            if bool(visible.any()):

                out[visible] = self.encoders[m](x[visible])

            if bool((~visible).any()):

                out[~visible] = self.missing_bank[indices[~visible], i]

            encoded.append(out)

            patch_rows[m] = int(visible.sum())

        logits = self.fusion(*encoded, expert_indices=indices).squeeze(-1)

        router = self.fusion.gate_loss()  # Sum over three modality calls, exactly as official main.

        if not isinstance(router, torch.Tensor) or router.ndim != 0:

            raise RuntimeError('Official gate loss is absent or non-scalar')

        if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(router)):

            raise FloatingPointError('Official Flex-MoE prediction or gate loss is non-finite; stop')

        self._last_router_loss = router

        self.last_logits = logits.detach()

        self.last_forward_metadata = {

            'batch_size': len(availability), 'patch_encoded_rows': patch_rows,

            'tokens_per_modality': 16, 'feature_tokens_total': 48,

            'missing_bank_shape': list(self.missing_bank.shape),

            'gate_calls_per_forward': [len(g.topk_logits) for g in self._gates()],

            'full_modality_index': 0, 'raw_missing_features_encoded': False,

        }

        return logits

    def loss_batch(self, features, availability, y, pos_weight=1.0):

        logits = self.forward(features, availability)

        y = y.to(device=logits.device, dtype=logits.dtype)

        if y.shape != logits.shape or not bool(torch.isfinite(y).all()) or not bool(((y == 0) | (y == 1)).all()):

            raise ValueError('Binary labels must align with [B] logits')

        pw = torch.as_tensor(pos_weight, device=logits.device, dtype=logits.dtype)

        if pw.numel() != 1 or not bool(torch.isfinite(pw).all()) or not bool((pw > 0).all()):

            raise ValueError('pos_weight must be a positive finite scalar')

        classification = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)

        router = self._last_router_loss

        total = classification + FIXED_CONFIG['gate_loss_weight'] * router

        if not bool(torch.isfinite(total)):

            raise FloatingPointError('Non-finite Flex-MoE training objective; stop')

        self.last_loss_metadata = {

            **self.last_forward_metadata,

            'classification': float(classification.detach()), 'router': float(router.detach()),

            'router_weight': 0.01, 'router_weighted': float((0.01 * router).detach()),

            'total': float(total.detach()), 'pos_weight': float(pw.detach().reshape(())),

            'supervised_views_per_case': 1, 'auxiliary_hidden_raw_views': 0,

            'loss_formula': 'mean BCEWithLogits(primary observed view) + 0.01 * original accumulated gate loss',

            'forced_top1_routing_added': False,

        }

        return total, {'classification': classification, 'router': router, 'total': total}

    def active_parameter_names(self, availability):

        """Expected gradients for this batch, retaining packed unused expert rows."""

        available_modalities = {m for i, m in enumerate(MODALITIES) if bool(availability[:, i].any())}

        any_missing = bool((~availability).any())

        names = []

        for name, param in self.named_parameters():

            if not param.requires_grad:

                continue

            if name == 'missing_bank' and not any_missing:

                continue

            if name.startswith('encoders.') and name.split('.')[1] not in available_modalities:

                continue

            names.append(name)

        return names

    def metadata(self):

        return {

            'method': 'Flex-MoE (adapted)', 'config': self.adapter_config,

            'official_flex_commit': FLEX_COMMIT, 'official_fastmoe_commit': FASTMOE_COMMIT,

            'official_source_sha256': SOURCE_SHA256, 'official_ast': OFFICIAL_AST_EVIDENCE,

            'combination_map': COMBINATION_MAP,

            'parameters_total': sum(p.numel() for p in self.parameters()),

            'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad),

            'backend': 'author unmodified BruteForceMoELinear single-device PyTorch numerical reference',

            'cuda_extension_parity_executed': False,

            'source_encoder_training': False, 'source_features': INPUT_DIMS,

            'scientific_adaptations': [

                'Frozen CXR/ECG/Labs vectors replace original task encoders; author PatchEmbeddings remain trainable.',

                'Three modalities imply 7 bank combination entries and 48 feature-coordinate tokens, not temporal or image-patch observations.',

                'Binary one-logit BCE replaces original multiclass CE; original 0.01 gate auxiliary objective retained.',

                'Registered full50 masks replace observed missing patterns; availability sorting is retained for epochs 1-5, followed by the registered shuffle.',

                'Registered macro-seven AUPRC/Brier validation control replaces author validation accuracy control.',

                'Actual official gate code uses CE guidance, no hard forced designated top1; specialized balance excludes expert column zero.',

            ],

            'engineering_adaptations': [

                'Selected official class ASTs executed unchanged; original data/training module top levels never imported.',

                'Reference backend replaces unavailable single-device FastMoE CUDA dispatch; no distributed support.',

                'Consume/retain per-forward router loss and clear only debug top-k index history between batches.',

            ],

        }

