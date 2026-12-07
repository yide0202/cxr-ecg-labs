"""Synthetic-only tests; no clinical data or optimizer steps."""
from pathlib import Path
import hashlib
import itertools
import sys
import unittest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/baselines'))
from cmf import (CMFAdapter, COMBINATIONS, DIMS, HIDDEN_DIM, PROJECTOR_DIM,
                         MODALITIES, VIEW_PAIRS, OfficialContrastiveLoss,
                         official_source_metadata, verify_official_sources)


def synthetic(batch=4):
    return {m: torch.randn(batch, dimension) for m, dimension in DIMS.items()}


def mask(code, batch=4):
    return torch.tensor([c == '1' for c in code], dtype=torch.bool).expand(batch, -1)


class CMFAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(413)
        self.x = synthetic()
        self.y = torch.tensor([0., 1., 0., 1.])

    def test_official_source_hashes_and_exact_fragments(self):
        result = official_source_metadata()
        self.assertEqual(result['files'], verify_official_sources())
        self.assertEqual(len(result['exact_ast_fragments']), 7)
        self.assertEqual(result['commit'], '8040d96b2dec48cf8fc7d13b45e15af0d07952ed')

    def test_seven_forward_shapes_and_normalized_contrastive(self):
        for stage in ('contrastive', 'supervised'):
            model = CMFAdapter(stage).eval()
            for code in COMBINATIONS:
                value = model(self.x, mask(code))
                self.assertEqual(value.shape, (4, 128) if stage == 'contrastive' else (4,))
                self.assertTrue(torch.isfinite(value).all())
                if stage == 'contrastive':
                    torch.testing.assert_close(value.norm(dim=1), torch.ones(4), rtol=1e-5, atol=1e-6)

    def test_all_loss_parameters_receive_finite_gradients_without_updates(self):
        for stage in ('contrastive', 'supervised'):
            model = CMFAdapter(stage).train()
            before = {k: v.clone() for k, v in model.state_dict().items()}
            terms = model.loss_terms(self.x, self.y)
            terms['total'].backward()
            for name, value in model.named_parameters():
                self.assertIsNotNone(value.grad, name)
                self.assertTrue(torch.isfinite(value.grad).all(), name)
            for modality in MODALITIES:
                self.assertGreater(model.empty_tokens[modality].token.grad.abs().sum().item(), 0)
            self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))

    def test_each_seven_supervised_views_backward(self):
        model = CMFAdapter('supervised')
        for code in COMBINATIONS:
            model.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(self.x, mask(code)), self.y).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_missing_changed_extreme_or_nonfinite_content_invariant(self):
        for stage in ('contrastive', 'supervised'):
            model = CMFAdapter(stage).eval()
            for code in COMBINATIONS:
                expected = model(self.x, mask(code))
                for sentinel in (float('nan'), float('inf'), -1e30):
                    changed = {m: value.clone() for m, value in self.x.items()}
                    for index, modality in enumerate(MODALITIES):
                        if code[index] == '0':
                            changed[modality].fill_(sentinel)
                    self.assertTrue(torch.equal(expected, model(changed, mask(code))))

    def test_mixed_masks_match_independent_rows(self):
        model = CMFAdapter('supervised').eval()
        x = synthetic(7)
        masks = torch.tensor([[c == '1' for c in code] for code in COMBINATIONS])
        batched = model(x, masks)
        separate = torch.cat([model({m: v[i:i+1] for m, v in x.items()}, masks[i:i+1])
                              for i in range(7)])
        torch.testing.assert_close(batched, separate, rtol=1e-5, atol=1e-6)

    def test_reject_000_nonbool_and_available_nan(self):
        model = CMFAdapter('supervised')
        for bad in (torch.zeros(4, 3, dtype=torch.bool), torch.ones(4, 3)):
            with self.assertRaises(ValueError): model(self.x, bad)
        bad_x = {m: v.clone() for m, v in self.x.items()}
        bad_x['cxr'][0, 0] = float('nan')
        with self.assertRaises(ValueError): model(bad_x, mask('111'))

    def test_official_sigmoid_pair_formula_and_both_side_gradient(self):
        criterion = OfficialContrastiveLoss('bce')
        q = F.normalize(torch.randn(4, 128), dim=1).detach().requires_grad_()
        k = F.normalize(torch.randn(4, 128), dim=1).detach().requires_grad_()
        actual = criterion(q, k, label=self.y)
        target = (self.y[:, None] == self.y[None, :]).to(q.dtype)
        expected = F.binary_cross_entropy_with_logits(
            torch.einsum('nc,kc->nk', q, k) * criterion.log_scale.exp() + criterion.bias, target)
        self.assertTrue(torch.equal(actual, expected))
        actual.backward()
        for v in (q, k, criterion.log_scale, criterion.bias):
            self.assertIsNotNone(v.grad)
            self.assertGreater(v.grad.abs().sum().item(), 0)
        self.assertAlmostEqual(float(criterion.log_scale.detach()), float(torch.tensor(10.).log()))
        self.assertEqual(float(criterion.bias.detach()), -10.)

    def test_exact_21_pair_mean_with_single_shared_criterion(self):
        model = CMFAdapter('contrastive').eval()
        terms = model.loss_terms(self.x, self.y)
        self.assertEqual(len(VIEW_PAIRS), 21)
        self.assertEqual(sum(k.startswith('pair_') for k in terms), 21)
        expected = torch.stack([terms['pair_' + a + '_' + b] for a, b in VIEW_PAIRS]).mean()
        self.assertTrue(torch.equal(terms['total'], expected))
        self.assertEqual(sum(isinstance(m, OfficialContrastiveLoss) for m in model.modules()), 1)

    def test_smd_is_seven_bce_sum_not_full50_weighted_or_mean(self):
        model = CMFAdapter('supervised').eval()
        terms = model.loss_terms(self.x, self.y)
        logits = model.all_views(self.x)
        expected_parts = [F.binary_cross_entropy_with_logits(logits[c], self.y) for c in COMBINATIONS]
        expected = torch.stack(expected_parts).sum()
        self.assertTrue(torch.equal(terms['total'], expected))
        for code, value in zip(COMBINATIONS, expected_parts):
            self.assertTrue(torch.equal(terms['bce_' + code], value))
        self.assertFalse(torch.allclose(terms['total'], expected / 7))

    def test_stage_transfer_keeps_new_head_and_discards_projector_and_criterion(self):
        contrast = CMFAdapter('contrastive')
        classifier = CMFAdapter('supervised')
        initial_head = {k: v.clone() for k, v in classifier.state_dict().items()
                        if k.startswith('classifier.proj.')}
        report = classifier.load_contrastive_state_dict(contrast.state_dict())
        for name in report['transferred_keys']:
            self.assertTrue(torch.equal(classifier.state_dict()[name], contrast.state_dict()[name]))
        for name, value in initial_head.items():
            self.assertTrue(torch.equal(value, classifier.state_dict()[name]))
        self.assertFalse(any('criterion.' in k or 'classifier.proj.0.' in k for k in classifier.state_dict()))
        self.assertFalse(report['projector_inherited'])
        with self.assertRaises(ValueError): classifier.load_contrastive_state_dict(classifier.state_dict())
        with self.assertRaises(ValueError): contrast.load_contrastive_state_dict(contrast.state_dict())

    def test_fixed_parameter_counts_and_no_extra_hidden_activation(self):
        self.assertEqual(HIDDEN_DIM, 832)
        self.assertEqual(PROJECTOR_DIM, 128)
        supervised = CMFAdapter('supervised')
        contrast = CMFAdapter('contrastive')
        self.assertEqual(supervised.parameter_count(), 2092481)
        self.assertEqual(contrast.parameter_count(), 2891330)
        self.assertEqual(len(contrast.fuser.mlp.projs), 1)
        self.assertEqual([type(m).__name__ for m in contrast.classifier.proj],
                         ['Linear', 'Linear', 'LPNorm'])
        self.assertEqual(supervised.classifier.dropout.p, .1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
