"""Targeted SimMLM adaptation tests; no clinical/test data or training runs."""
import sys
import os
from pathlib import Path
import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/baselines'))
from simmlm import SimMLMAdapter, FEATURE_DIMS, nested_view_masks, mofe_loss


def fixture():
    torch.manual_seed(901)
    heads = {name: {"weight": torch.randn(1, dim)*0.01, "bias": torch.randn(1)*0.01}
             for name, dim in zip(("cxr", "ecg", "labs"), FEATURE_DIMS)}
    model = SimMLMAdapter(heads)
    features = [torch.randn(7, dim) for dim in FEATURE_DIMS]
    masks = torch.tensor([[int(c) for c in f"{i:03b}"] for i in range(1,8)])
    return model, features, masks, heads


def test_all_seven_shapes_mask_weights_and_gradients():
    model, features, masks, _ = fixture()
    result = model.forward_with_details(features, masks)
    assert result["logits"].shape == (7,)
    assert bool(torch.isfinite(result["logits"]).all())
    assert torch.equal(result["weights"][masks == 0], torch.zeros_like(result["weights"][masks == 0]))
    torch.testing.assert_close(result["weights"].sum(1), torch.ones(7), atol=1e-7, rtol=1e-7)
    result["logits"].square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert bool(torch.isfinite(param.grad).all()), name
        assert float(param.grad.abs().sum()) > 0, name


def test_direct_official_dmome_logit_formula():
    model, features, masks, _ = fixture()
    masked = [torch.where(masks[:,i:i+1].bool(), x, torch.zeros_like(x)) for i,x in enumerate(features)]
    w = torch.softmax(model.router(torch.cat(masked,1)).masked_fill(~masks.bool(), -torch.inf),1)
    z = torch.stack([h(x).squeeze(1) for h,x in zip(model.experts,masked)],1)
    expected = (w*z).sum(1)
    torch.testing.assert_close(model(features,masks), expected, rtol=0, atol=0)
    # Probability-weighted averaging is not the published default.
    assert not torch.allclose(expected.sigmoid(), (w*z.sigmoid()).sum(1), atol=1e-7)


def test_singleton_exactly_reproduces_source_logit():
    model, features, masks, heads = fixture()
    actual = model(features,masks)
    for row, i in ((0,2),(1,1),(3,0)):
        name=("cxr","ecg","labs")[i]
        expected=F.linear(features[i][row:row+1],heads[name]["weight"],heads[name]["bias"]).squeeze()
        torch.testing.assert_close(actual[row],expected,rtol=1e-6,atol=1e-7)


def test_masked_real_content_including_nan_cannot_affect_result():
    model, features, masks, _ = fixture()
    first=model(features,masks)
    altered=[x.clone() for x in features]
    for i,x in enumerate(altered):
        x[masks[:,i]==0]=float("nan")
    torch.testing.assert_close(first,model(altered,masks),rtol=0,atol=0)


def test_feature_no_gradient_and_head_copies_independent():
    model, features, masks, heads = fixture()
    before={name:{k:v.clone() for k,v in state.items()} for name,state in heads.items()}
    features=[x.requires_grad_(True) for x in features]
    model(features,masks).sum().backward()
    for x in features:
        assert x.grad is None
    with torch.no_grad():
        model.experts[0].weight.add_(1)
    for name,state in heads.items():
        for k,v in state.items():
            assert torch.equal(v,before[name][k])


def test_nested_masks_keep_primary_and_are_deterministic_without_global_rng():
    _,_,masks,_=fixture()
    masks=masks.repeat(100,1)
    old=masks.clone()
    global_state=torch.random.get_rng_state().clone()
    a=nested_view_masks(masks,torch.Generator().manual_seed(822))
    b=nested_view_masks(masks,torch.Generator().manual_seed(822))
    assert all(torch.equal(x,y) for x,y in zip(a,b))
    assert torch.equal(global_state,torch.random.get_rng_state())
    more,fewer,is_more=a
    assert torch.equal(old,masks)
    assert bool((~fewer | more).all())
    assert bool((more.sum(1)>fewer.sum(1)).all())
    assert bool((fewer.sum(1)>=1).all())
    assert torch.equal(torch.where(is_more[:,None],more,fewer),masks.bool())


def test_mofe_matches_official_per_case_positive_part_and_both_view_mean():
    more=torch.tensor([0.8,-0.2,-1.2,2.0],requires_grad=True)
    fewer=torch.tensor([-0.5,-0.8,0.2,1.3],requires_grad=True)
    y=torch.tensor([1.,0.,1.,0.])
    # Reproduce released BlendedLoss BCE branch, lines33/41-47/50-55.
    bce=F.binary_cross_entropy(torch.sigmoid(torch.cat((more,fewer))),torch.cat((y,y)),reduction="none")
    expected=bce.mean()+0.1*(bce[:4]-bce[4:]).clamp(min=0).mean()
    result=mofe_loss(more,fewer,y)
    torch.testing.assert_close(result["loss"],expected,rtol=1e-6,atol=1e-7)
    result["loss"].backward()
    assert bool(torch.isfinite(more.grad).all()) and bool(torch.isfinite(fewer.grad).all())
    assert float(more.grad.abs().sum())>0 and float(fewer.grad.abs().sum())>0


def test_loss_terms_precomputed_pair_matches_wrapper():
    model,features,masks,_=fixture()
    y=torch.tensor([0.,1.,0.,1.,0.,1.,0.])
    more,fewer,is_more=nested_view_masks(masks,torch.Generator().manual_seed(42))
    partner=torch.where(is_more[:,None],fewer,more)
    a=model.loss_terms(features,y,masks,partner)
    b=model.paired_loss(features,y,masks,torch.Generator().manual_seed(42))
    for key in ("loss","task_bce","mofe_loss","primary_bce","auxiliary_bce"):
        torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    torch.testing.assert_close(a["task_bce"],0.5*(a["primary_bce"]+a["auxiliary_bce"]))


def test_invalid_masks_pairs_and_dimensions_rejected():
    model,features,masks,_=fixture()
    bad=masks.clone();bad[0]=0
    with pytest.raises(ValueError,match="000"):
        model(features,bad)
    bad=masks.clone();bad[0,0]=2
    with pytest.raises(ValueError,match="binary"):
        model(features,bad)
    with pytest.raises(ValueError,match="nested"):
        model.loss_terms(features,torch.zeros(7),masks,masks)
    badfeatures=features.copy();badfeatures[0]=features[0][:,:100]
    with pytest.raises(ValueError,match="shape"):
        model(badfeatures,masks)


def test_fixed_parameter_count():
    model,_,_,_=fixture()
    assert sum(p.numel() for p in model.parameters())==322502


def test_existing_source_head_layout():
    if 'TOPIC1_BASELINE_ROOT' not in os.environ:
        pytest.skip('Requires authorized, locally prepared source classifier heads')
    root=Path(os.environ['TOPIC1_BASELINE_ROOT'])
    for i in range(1,6):
        path=root / "inputs" / "source_heads" / f"seed{i:02d}.pt"
        assert path.exists()
        heads=torch.load(path,map_location="cpu",weights_only=True)
        copied=SimMLMAdapter(heads)
        for name,head in zip(("cxr","ecg","labs"),copied.experts):
            for k,v in head.state_dict().items():
                assert torch.equal(v,heads[name][k])
