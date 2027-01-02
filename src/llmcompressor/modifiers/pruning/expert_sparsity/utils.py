"""
Utilities shared by the expert pruning modifiers: MoE layer detection and
structural expert pruning.
"""

from collections import OrderedDict

import torch
import torch.nn as nn
from compressed_tensors.offload.utils import to_tensor

from llmcompressor.modeling.restructures.moe.linear_experts import (
    ExpertMLP,
    LinearExperts2D,
)

__all__ = [
    "get_experts_router",
    "get_score_correction_bias",
    "prune_moe_layer",
    "reorder_router",
]


ROUTER_ATTRS = ["router", "gate"]


def get_experts_router(
    moe_name: str, moe_module: torch.nn.Module
) -> tuple[LinearExperts2D | None, torch.nn.Module | None]:
    """
    Get the experts and router layers from an MoE layer

    :param moe_name: fqn of moe module
    :param moe_module: moe module with router and expert children
    """

    from llmcompressor.modeling.restructures.moe.gpt_oss import GptOssLinearExperts
    from llmcompressor.modeling.restructures.moe.llama4 import Llama4LinearExperts

    experts = None
    router = None
    for name, child in moe_module.named_children():
        if isinstance(child, (GptOssLinearExperts, Llama4LinearExperts)):
            raise ValueError(f"Found unsupported MoE layer {child.__class__}")
        elif isinstance(child, LinearExperts2D):
            experts = child
        elif name in ROUTER_ATTRS:
            router = child

    if experts is not None and router is not None:
        return experts, router

    elif experts is not None and router is None:
        raise ValueError(
            f"Could not find router. Please ensure that one of {moe_name} + "
            f"{ROUTER_ATTRS} exists or the router name is listed in "
            "`src/llmcompressor/modifiers/pruning/expert_sparsity/utils.py::ROUTER_ATTRS`"
        )

    return None, None


def get_score_correction_bias(
    router: nn.Module, moe_module: nn.Module | None = None
) -> tuple[nn.Module, torch.Tensor] | None:
    """Find and validate the router's per-expert bias and return its owner and value.

    ERNIE-4.5 stores the bias under the router's ``moe_statics`` module, while
    Hy3 stores it on the enclosing MoE block. Only a vector or a single row
    can broadcast across tokens without changing the expert axis.
    """
    for owner in (router, getattr(router, "moe_statics", None), moe_module):
        if owner is None:
            continue
        bias = getattr(owner, "e_score_correction_bias", None)
        if isinstance(bias, torch.Tensor):
            num_experts = router.weight.shape[0]
            if bias.shape not in ((num_experts,), (1, num_experts)):
                raise ValueError(
                    f"Expected e_score_correction_bias of shape ({num_experts},) or "
                    f"(1, {num_experts}), got {tuple(bias.shape)}"
                )
            return owner, bias
    return None


def prune_moe_layer(
    moe_name: str,
    moe_module: torch.nn.Module,
    retained: list[int],
    prune_router: bool = True,
) -> list[int]:
    """
    Structurally prune a MoE block to keep only ``retained`` experts: slice the
    expert ``ModuleList`` and update expert-count attributes. Offload-safe:
    experts are kept as existing module objects, so offload state travels with
    them.

    :param moe_name: name of the MoE block, used for error reporting
    :param moe_module: the MoE block module
    :param retained: indices of the experts to keep, in their new order
    :param prune_router: also shrink the router, any score-correction bias, and
        the router's expert-count attributes to the retained experts. When
        False, the router is left untouched for callers which keep routing to
        the dropped experts -- e.g. MoNe, which collapses them into novices and
        reorders the router rows itself
    :return: the retained expert indices
    """
    assert retained is not None, "Attempted to prune an moe that was ignored"
    experts, router = get_experts_router(moe_name, moe_module)

    # Preserve non-expert modules (e.g., act_fn in LinearExperts2D)
    # These are modules that are not instances of ExpertMLP subclasses
    non_expert_modules = {}
    for key, module in experts._modules.items():
        if not isinstance(module, ExpertMLP):
            non_expert_modules[key] = module

    # Rebuild experts with retained experts and non-expert mdoules
    new_modules = OrderedDict(
        ((str(i), experts[pos]) for i, pos in enumerate(retained))
    )
    new_modules.update(non_expert_modules)

    # Validate the correction bias before replacing any experts.
    if prune_router:
        reorder_router(router, retained, moe_module=moe_module)
    experts._modules = new_modules

    # Update num_experts for any other modules in the layer that may track it.
    # The router is excluded when it is not pruned: it keeps its full width so
    # the dropped experts stay routable
    holders = (moe_module, experts, router) if prune_router else (moe_module, experts)
    for holder in holders:
        for key in ["num_experts", "n_experts", "n_routed_experts"]:
            if isinstance(getattr(holder, key, None), int):
                setattr(holder, key, len(retained))

    return retained


def reorder_router(
    router: nn.Module, order: list[int], moe_module: nn.Module | None = None
) -> None:
    """
    Reorder a router's rows to ``order``: its weight (plus any bias or
    score-correction bias) is indexed by ``order``, and ``out_features`` is set
    to ``len(order)``.

    Passing a subset of the experts shrinks the router to those rows (plain
    expert pruning); passing a full permutation keeps its width while
    reordering the rows, so e.g. MoNe's novices can keep occupying the rows
    which follow the retained experts.
    """
    router_weight: torch.nn.Parameter | None = getattr(router, "weight", None)
    router_bias: torch.nn.Parameter | None = getattr(router, "bias", None)
    router_out_features: int | None = getattr(router, "out_features", None)
    if not isinstance(router_weight, nn.Parameter):
        raise ValueError("Unexpected MoE router. Router must have `weight` attribute")

    retained_t = torch.tensor(order, dtype=torch.long, device=router_weight.device)

    correction = get_score_correction_bias(router, moe_module)
    if correction is not None:
        owner, e_bias = correction
        idx = retained_t
        if idx.device != e_bias.device:
            idx = torch.tensor(order, dtype=torch.long, device=e_bias.device)
        new_escore = e_bias.detach().index_select(-1, idx).contiguous()
        owner.e_score_correction_bias = to_tensor(new_escore, e_bias)

    new_weight = router_weight.detach()[retained_t].contiguous()
    router.weight = torch.nn.Parameter(
        new_weight, requires_grad=router_weight.requires_grad
    )
    if router_bias is not None:
        new_bias = router_bias.detach()[retained_t].contiguous()
        router.bias = torch.nn.Parameter(
            new_bias, requires_grad=router_bias.requires_grad
        )

    if router_out_features is not None:
        router.out_features = len(order)
