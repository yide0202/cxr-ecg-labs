"""SimMLM adapted to frozen Topic1 features; no source encoder is updated.

Official basis (commit c9be74ba913db08013b8e573ce6cbda25da9ea1a):
  models/dmome.py:108-126 -- masked softmax, expert LOGIT weighted sum.
  loss/blended_loss.py:35-55 -- two-view task mean plus positive-part MoFe.
  train/trainer_joint_training.py:38-50 -- concatenate more/less batches.
  dataset/processors.py:287-313 -- strictly nested nonempty modality sets.

Adaptations: three scalar BCE experts; pretrained task heads applied to fixed
features; a predeclared 2496 -> 128 -> 3 ReLU MLP gate; primary masks supplied by
unchanged full50 protocol, with one same-patient nested auxiliary view. Stage1
is reused from independently trained official source heads; Stage2 jointly
updates the local head copies and gate. This is NOT probability averaging.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch
from torch import Tensor, nn
from torch.nn import functional as F

MODALITIES = ("cxr", "ecg", "labs")
FEATURE_DIMS = (2048, 320, 128)
OFFICIAL_COMMIT = "c9be74ba913db08013b8e573ce6cbda25da9ea1a"
MOFE_WEIGHT = 0.1


def validate_mask(availability: Tensor, batch: int | None = None) -> Tensor:
    if availability.ndim != 2 or availability.shape[1] != 3:
        raise ValueError("availability must have shape [B,3] in CXR/ECG/Labs order")
    if batch is not None and availability.shape[0] != batch:
        raise ValueError("feature/mask batch mismatch")
    if not bool(torch.all((availability == 0) | (availability == 1))):
        raise ValueError("availability must be binary")
    mask = availability.bool()
    if not bool(mask.any(dim=1).all()):
        raise ValueError("000 is not a valid SimMLM input")
    return mask


def nested_view_masks(primary_mask: Tensor, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
    """Retain every primary mask, add one strictly nested view of the SAME case.

    If primary has >=2 modalities it is the richer member; choose uniformly
    among its nonempty proper subsets. If it is a singleton, keep it as the
    fewer member and uniformly choose among its strict supersets. The explicit
    CPU generator is independent of training shuffle/mask/global model RNG.
    Returns (more_mask, fewer_mask, primary_is_more); no primary mask changes.
    """
    if generator.device.type != "cpu":
        raise ValueError("nested-view generator must be a separate CPU generator")
    mask = validate_mask(primary_mask).detach().cpu()
    combinations = torch.tensor([[int(c) for c in f"{i:03b}"] for i in range(1, 8)], dtype=torch.bool)
    more, fewer = mask.clone(), mask.clone()
    primary_is_more = mask.sum(dim=1) >= 2
    for i, primary in enumerate(mask):
        if bool(primary_is_more[i]):
            eligible = torch.all(~combinations | primary, dim=1) & torch.any(combinations != primary, dim=1)
            candidates = combinations[eligible]
            fewer[i] = candidates[int(torch.randint(len(candidates), (1,), generator=generator))]
        else:
            eligible = torch.all(~primary | combinations, dim=1) & torch.any(combinations != primary, dim=1)
            candidates = combinations[eligible]
            more[i] = candidates[int(torch.randint(len(candidates), (1,), generator=generator))]
    return more.to(primary_mask.device), fewer.to(primary_mask.device), primary_is_more.to(primary_mask.device)


def mofe_loss(more_logits: Tensor, fewer_logits: Tensor, labels: Tensor, weight: float = MOFE_WEIGHT) -> dict[str, Tensor]:
    """Official released-code reduction, adapted from Dice+BCE to task BCE.

    L = mean over BOTH views of per-case BCE + weight * mean(relu(BCE_more-BCE_fewer)).
    Both views remain differentiable; there is no stop-gradient teacher.
    BCEWithLogits is the stable equivalent of official sigmoid + BCELoss.
    """
    if more_logits.ndim != 1 or fewer_logits.shape != more_logits.shape or labels.shape != more_logits.shape:
        raise ValueError("MoFe expects paired [B] logits and one [B] label vector")
    if weight < 0:
        raise ValueError("MoFe weight must be nonnegative")
    labels = labels.to(device=more_logits.device, dtype=more_logits.dtype)
    more_bce = F.binary_cross_entropy_with_logits(more_logits, labels, reduction="none")
    fewer_bce = F.binary_cross_entropy_with_logits(fewer_logits, labels, reduction="none")
    task_bce = torch.cat((more_bce, fewer_bce)).mean()
    ranking = (more_bce - fewer_bce).clamp_min(0).mean()
    return {
        "loss": task_bce + weight * ranking,
        "task_bce": task_bce,
        "mofe_loss": ranking,
        "weighted_mofe_loss": weight * ranking,
        "bce_more": more_bce.mean(),
        "bce_fewer": fewer_bce.mean(),
        "per_case_bce_more": more_bce,
        "per_case_bce_fewer": fewer_bce,
    }


class SimMLMAdapter(nn.Module):
    """Three co-trained scalar experts + DMoME logit gate on frozen features."""

    def __init__(self, source_heads: Mapping[str, Mapping[str, Tensor]], gate_hidden: int = 128):
        super().__init__()
        if gate_hidden != 128:
            raise ValueError("U13-EXT01 gate hidden size is predeclared as 128; no search")
        if set(source_heads) != set(MODALITIES):
            raise ValueError("exactly the same-seed cxr/ecg/labs source heads are required")
        self.experts = nn.ModuleList([nn.Linear(dim, 1) for dim in FEATURE_DIMS])
        for name, dim, head in zip(MODALITIES, FEATURE_DIMS, self.experts):
            state = source_heads[name]
            if set(state) != {"weight", "bias"} or state["weight"].shape != (1, dim) or state["bias"].shape != (1,):
                raise ValueError(f"invalid pretrained {name} task head")
            if not all(bool(torch.isfinite(v).all()) for v in state.values()):
                raise ValueError(f"nonfinite pretrained {name} task head")
            head.load_state_dict({k: v.detach().clone() for k, v in state.items()})
        # Fixed vector-input adaptation; paper Sec4.2 UPMC uses an MLP gate.
        self.router = nn.Sequential(nn.Linear(sum(FEATURE_DIMS), gate_hidden), nn.ReLU(), nn.Linear(gate_hidden, 3))

    def forward_with_details(self, features: Sequence[Tensor], availability: Tensor) -> dict[str, Tensor]:
        if len(features) != 3:
            raise ValueError("three frozen feature arrays are required")
        batch = features[0].shape[0]
        mask = validate_mask(availability, batch)
        safe_features = []
        for i, (feature, dim) in enumerate(zip(features, FEATURE_DIMS)):
            if feature.shape != (batch, dim):
                raise ValueError(f"{MODALITIES[i]} feature shape mismatch")
            if feature.dtype != torch.float32:
                raise ValueError("U13-EXT01 requires FP32 features")
            # Detach guarantees no upstream encoder gradient. where, unlike
            # multiplication, also discards NaN/Inf placed in a missing input.
            safe = torch.where(mask[:, i:i+1], feature.detach(), torch.zeros_like(feature))
            if not bool(torch.isfinite(safe).all()):
                raise ValueError("nonfinite AVAILABLE feature")
            safe_features.append(safe)
        gate_logits = self.router(torch.cat(safe_features, dim=1)).masked_fill(~mask, float("-inf"))
        weights = torch.softmax(gate_logits, dim=1)
        expert_logits = torch.stack([head(feature).squeeze(-1) for head, feature in zip(self.experts, safe_features)], dim=1)
        expert_logits = expert_logits.masked_fill(~mask, 0.0)
        logits = (weights * expert_logits).sum(dim=1)
        return {"logits": logits, "weights": weights, "expert_logits": expert_logits}

    def forward(self, features: Sequence[Tensor], availability: Tensor) -> Tensor:
        return self.forward_with_details(features, availability)["logits"]

    def paired_loss(self, features: Sequence[Tensor], labels: Tensor, primary_mask: Tensor,
                    auxiliary_generator: torch.Generator, weight: float = MOFE_WEIGHT) -> dict[str, Tensor]:
        more, fewer, primary_is_more = nested_view_masks(primary_mask, auxiliary_generator)
        paired_features = [torch.cat((x, x), dim=0) for x in features]
        logits = self(paired_features, torch.cat((more, fewer), dim=0))
        batch = len(labels)
        result = mofe_loss(logits[:batch], logits[batch:], labels, weight)
        result["primary_bce"] = torch.where(primary_is_more, result["per_case_bce_more"], result["per_case_bce_fewer"]).mean()
        result["auxiliary_bce"] = torch.where(primary_is_more, result["per_case_bce_fewer"], result["per_case_bce_more"]).mean()
        result.update(more_mask=more, fewer_mask=fewer, primary_is_more=primary_is_more)
        return result

    def loss_terms(self, features: Sequence[Tensor], labels: Tensor,
                   primary_mask: Tensor, partner_mask: Tensor,
                   weight: float = MOFE_WEIGHT) -> dict[str, Tensor]:
        """Use pre-generated same-case pair masks without consuming any RNG.

        Trainer should generate all partner masks before epoch iteration using
        its separately recorded SeedSequence/CPU generator, then index them by
        exactly the same admission indices as primary masks and features.
        """
        primary = validate_mask(primary_mask, len(labels))
        partner = validate_mask(partner_mask, len(labels))
        primary_superset = torch.all(~partner | primary, dim=1)
        partner_superset = torch.all(~primary | partner, dim=1)
        different = torch.any(primary != partner, dim=1)
        if not bool(((primary_superset | partner_superset) & different).all()):
            raise ValueError("MoFe pairs must be strictly nested, not equal/incomparable")
        more = torch.where(primary_superset[:, None], primary, partner)
        fewer = torch.where(primary_superset[:, None], partner, primary)
        logits = self([torch.cat((x, x), dim=0) for x in features], torch.cat((more, fewer), dim=0))
        batch = len(labels)
        result = mofe_loss(logits[:batch], logits[batch:], labels, weight)
        result["primary_bce"] = torch.where(primary_superset, result["per_case_bce_more"], result["per_case_bce_fewer"]).mean()
        result["auxiliary_bce"] = torch.where(primary_superset, result["per_case_bce_fewer"], result["per_case_bce_more"]).mean()
        result.update(more_mask=more, fewer_mask=fewer, primary_is_more=primary_superset)
        return result
