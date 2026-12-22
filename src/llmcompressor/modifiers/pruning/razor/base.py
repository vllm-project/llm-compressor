"""
RAZOR (pruning Replaceable experts via consensus residuals) modifier for
MoE models.

See: https://arxiv.org/abs/2609.30465
"""

from functools import partial
from typing import Literal

import torch
import torch.nn.functional as F
from compressed_tensors.config import MoESparsityMethod
from compressed_tensors.distributed import (
    get_source_rank,
    is_distributed,
    wait_for_comms,
)
from compressed_tensors.offload import disable_onloading
from loguru import logger
from pydantic import PrivateAttr
from torch import distributed as dist
from transformers.modeling_utils import local_torch_dtype

from llmcompressor.core import Event, State
from llmcompressor.modeling.restructures.moe.context import (
    get_calibrate_all_experts_flag,
)
from llmcompressor.modeling.restructures.moe.linear_experts import ExpertMLP
from llmcompressor.modifiers.pruning.expert_sparsity.base import (
    ExpertPruningModifierBase,
)
from llmcompressor.modifiers.pruning.expert_sparsity.utils import get_experts_router

__all__ = ["RazorPruningModifier"]

# token-level damage criteria (paper section 2.3): ``rcs`` scores each
# expert's routing-weighted consensus residual, ``rcs_loo`` additionally
# renormalizes over the surviving experts, and ``refill`` additionally
# credits the replacement expert the router would promote. RAZOR is
# ``refill`` under conditional RMS aggregation
DamageCriterion = Literal["rcs", "rcs_loo", "refill"]

# lower bound for the deletion denominators (paper appendix A.4.1 clamps
# them from below by 1e-6)
_DENOM_CLAMP = 1e-6

# lower bound for the selected-score sum, which normalizes the mixture
# weights and the refill pseudo-weight
_SCORE_SUM_CLAMP = 1e-20


def _apply_score_function(logits: torch.Tensor, score_function: str) -> torch.Tensor:
    """
    Transform raw router logits into nonnegative mixture scores.

    :param logits: router logits, ``[num_tokens, num_experts]``
    :param score_function: one of ``"softmax"``, ``"sigmoid"``,
        ``"sqrtsoftplus"``
    :return: the nonnegative scores, of the same shape as ``logits``
    """
    if score_function == "softmax":
        return logits.softmax(dim=-1)
    if score_function == "sigmoid":
        return logits.sigmoid()
    if score_function == "sqrtsoftplus":
        return F.softplus(logits).sqrt()
    raise ValueError(f"Unknown score function {score_function!r}")


def _token_damage(
    criterion: DamageCriterion,
    weights: torch.Tensor,
    residuals: torch.Tensor,
    refill_weights: torch.Tensor | None = None,
    refill_residuals: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute the token-level deletion damage of routed (token, expert) pairs.

    :param criterion: which damage quantity to evaluate (paper section 2.3):
        ``"rcs"`` is the routing-weighted consensus residual
        ``w_i * ||r_i||_2``, ``"rcs_loo"`` the exact single-deletion output
        change when the vacated slot is not refilled, and ``"refill"`` the
        exact change when the router promotes a replacement expert
    :param weights: ``[num_pairs]`` normalized mixture weights ``w_i`` of
        each pair's expert
    :param residuals: ``[num_pairs, hidden_dim]`` consensus residuals
        ``r_i = f_i - c`` of each pair's expert
    :param refill_weights: ``[num_pairs]`` pseudo-weights ``w_r`` of each
        pair's promoted replacement expert, or ``None`` when no unselected
        expert is available to promote (the refill term then vanishes and
        the refill criterion reduces to the leave-one-out one)
    :param refill_residuals: ``[num_pairs, hidden_dim]`` consensus residuals
        of the promoted replacement experts, aligned with
        ``refill_weights``
    :return: ``[num_pairs]`` deletion damage, one value per pair
    """
    if criterion == "rcs":
        return weights * residuals.norm(dim=-1)

    if criterion == "rcs_loo":
        return weights * residuals.norm(dim=-1) / (1 - weights).clamp_min(_DENOM_CLAMP)

    # criterion == "refill" (proposition 2 of the paper)
    scaled_residual = weights.unsqueeze(-1) * residuals
    if refill_weights is None or refill_residuals is None:
        # no unselected expert is available to promote, so ``w_r = 0`` and
        # the refill formula reduces to its fixed-support special case
        denominator = (1 - weights).clamp_min(_DENOM_CLAMP)
    else:
        scaled_residual = scaled_residual - refill_weights.unsqueeze(-1) * (
            refill_residuals
        )
        denominator = (1 - weights + refill_weights).clamp_min(_DENOM_CLAMP)
    return scaled_residual.norm(dim=-1) / denominator


class RazorPruningModifier(ExpertPruningModifierBase):
    """
    Prunes replaceable experts from MoE layers using the RAZOR saliency
    metric.

    RAZOR scores each expert by the damage its deletion would do to the
    routed mixture output, evaluated at a fixed layer input. Writing the
    routed mixture (the *consensus*) as

        ``c(x) = sum_{i in S(x)} w_i(x) * f_i(x)``

    over the router-selected experts ``S(x)``, their renormalized mixture
    weights ``w_i(x)`` and outputs ``f_i(x)``, the consensus residual of
    expert ``i`` is ``r_i(x) = f_i(x) - c(x)``. Deleting expert ``i``
    renormalizes the surviving weights and, when the router refills the
    vacated slot, promotes the highest-ranked unselected expert ``r`` with
    pseudo-weight ``w_r(x) = s_r(x) / sum_{j in S(x)} s_j(x)`` (its score
    over the selected-score sum). The exact token-level output change of a
    single deletion under this counterfactual is (proposition 2 of the
    paper)

        ``delta_i(x) = ||w_i(x) * r_i(x) - w_r(x) * r_r(x)||_2 / (1 - w_i(x) + w_r(x))``

    RAZOR accumulates ``delta_i^2`` and the routed-token count per expert
    and ranks experts by their conditional root mean square,

        ``S_j = sqrt(sum_t delta_j(t)^2 / max(n_j, 1))``

    over the ``n_j`` calibration tokens routed to expert ``j``, retaining
    the highest-scoring experts within each layer's sparsity budget. The
    ``criterion`` argument selects the token-level damage quantity:

    - ``"refill"`` (default; RAZOR proper): the refill-aware damage above,
    - ``"rcs_loo"``: the leave-one-out damage
      ``w_i * ||r_i||_2 / (1 - w_i)``, the exact single-deletion change when
      the vacated slot is *not* refilled (proposition 3 of the paper), and
    - ``"rcs"``: the routing-weighted consensus residual ``w_i * ||r_i||_2``.

    All criteria use forward computation alone: no gradients, subset search,
    or recovery training.

    The router scores are recomputed each batch from the router's linear
    projection of the experts-block input (the activations the router itself
    consumed), transformed by the router's native score function, which is
    read from the model config (defaulting to ``softmax``). Router linear
    biases are not modeled; an ``e_score_correction_bias``, when present on
    the router or the MoE block, steers which unselected expert is promoted
    -- matching the router's selection rule -- but is not added to the
    mixture weights. Under group-limited routing (``n_group > 1``) the
    promoted expert is approximated by the globally highest-ranked
    unselected expert.

    Under the refill criterion, the promoted expert is evaluated through the
    experts block's own forward: a forward pre-hook rewrites the block's
    routing to top-(k+1), appending the promoted expert as one extra slot
    with zero mixture weight. The block therefore evaluates exactly ``k+1``
    experts per token, while its output is unchanged up to float rounding
    (the zero-weight slot contributes nothing; only the experts' GEMM batch
    sizes change). With ``moe_calibrate_all_experts=True`` every expert
    already runs on every token, and the promoted expert's output is instead
    read from the recorded ones.

    :param sparsity: fraction of experts to remove per layer, in ``[0, 1)``.
        When ``0.0``, no experts are removed; saliency is still computed so
        that a ``report_path`` can be written, but the model weights and
        config are never modified.
    :param criterion: the token-level deletion damage to aggregate,
        ``"refill"`` (RAZOR), ``"rcs_loo"``, or ``"rcs"``.
    :param ignore: module name patterns to skip during MoE layer detection.
    :param report_path: optional path to a ``.json`` file where the per-expert
        statistics are written after calibration completes. The report is a JSON
        object mapping ``count`` and ``saliency`` to one inner list per MoE layer
        (ordered by layer). Use ``tools/plot_reap_report.py`` to generate a
        saliency visualization. Required when ``sparsity`` is ``0.0``, since the
        report is then the modifier's only output.

    Example recipe::

        RazorPruningModifier:
          sparsity: 0.25
    """

    # subclass configuration
    sparsity_method = MoESparsityMethod.PRUNE

    criterion: DamageCriterion = "refill"

    # per-batch expert outputs, keyed by layer name then expert index,
    # populated by the expert hooks and consumed and reset by the experts
    # block hook at the end of each batch
    _expert_outputs: dict[str, dict[int, torch.Tensor]] = PrivateAttr(
        default_factory=dict
    )

    # the router's true top-k per layer for the current batch, stashed by
    # the experts block pre-hook when it appends the promoted expert as one
    # extra zero-weight slot, and popped by the experts block hook
    _refill_slots: dict[str, int] = PrivateAttr(default_factory=dict)

    # -- lifecycle ------------------------------------------------------------

    def on_calibration_start(self, state: State, event: Event, **kwargs):
        """
        Register the base class's calibration hooks, plus the experts block
        pre-hook which routes the promoted expert through the block's own
        forward under the refill criterion.
        """
        super().on_calibration_start(state, event, **kwargs)

        if self.criterion != "refill":
            return

        model: torch.nn.Module = state.model
        for moe_name, moe in model.named_modules():
            experts, router = get_experts_router(moe_name, moe)
            if experts is None or router is None:
                continue

            _experts_block_pre_hook = partial(
                self.experts_block_pre_hook, moe_name, moe
            )
            self.register_hook(experts, _experts_block_pre_hook, "forward_pre")

    # -- statistics and saliency ---------------------------------------------

    def init_moe_stats(
        self,
        moe_name: str,
        num_experts: int,
        hidden_dim: int,
        device: torch.device,
    ):
        """
        Allocate the RAZOR accumulators for a layer.

        Creates the per-expert sums of squared token damage (from which the
        conditional RMS saliency is computed) and the routed-token counts,
        plus the per-batch expert-output buffers filled by
        :meth:`expert_hook`.

        :param moe_name: Name of the MoE layer
        :param num_experts: Number of experts in the layer
        :param hidden_dim: Unused by RAZOR
        :param device: The layer's execution device
        """
        with local_torch_dtype(self.precision), device:
            self._moe_stats[moe_name] = {
                "sum_sq_damage": torch.zeros(num_experts),
                "count": torch.zeros(num_experts, dtype=torch.int),
            }
        self._expert_outputs[moe_name] = {}

    def reduce_moe_stats(self, moe_name: str):
        """
        Reduce a layer's statistics across ranks, in place.

        Reduces the damage sums to the source rank, which alone computes
        the pruning decision and report from them, and all-reduces the
        per-expert counts so every rank agrees on whether the layer saw
        calibration data. Summing the squared damage and the counts before
        dividing pools the conditional RMS across ranks, rather than
        averaging per-rank RMS scores.

        :param moe_name: Name of the MoE layer whose stats to reduce
        """
        if not is_distributed():
            return

        stats = self._moe_stats[moe_name]
        pending = [
            dist.reduce(
                stats["sum_sq_damage"],
                dst=get_source_rank(),
                op=dist.ReduceOp.SUM,
                async_op=True,
            ),
            dist.all_reduce(stats["count"], op=dist.ReduceOp.SUM, async_op=True),
        ]
        wait_for_comms(pending)

    def saliency(self, moe_name: str) -> torch.Tensor:
        """
        Return the conditional RMS damage ``S_j`` per expert.

        The root mean square of the token-level deletion damage over the
        tokens routed to each expert; experts which saw no calibration
        tokens score zero.

        :param moe_name: Name of the MoE layer
        :return: Per-expert saliency, indexed by expert
        """
        stats = self._moe_stats[moe_name]
        return (stats["sum_sq_damage"] / stats["count"].clamp(min=1.0)).sqrt()

    # -- calibration hooks ----------------------------------------------------

    @torch.no_grad()
    def expert_hook(
        self,
        moe_name: str,
        expert_idx: int,
        module: ExpertMLP,
        args: tuple,
        output: torch.Tensor,
    ):
        """
        Record the expert's output for the current batch.

        Stores the output for :meth:`experts_block_hook` to consume at the
        end of the batch: the consensus, the residuals, and the deletion
        damage are all derived from these outputs. Under sparse refill
        execution the recorded output covers the expert's routed and refill
        rows alike, since :meth:`experts_block_pre_hook` routes the promoted
        expert through the block's forward.

        :param moe_name: Name of the MoE layer the expert belongs to
        :param expert_idx: Index of the expert within its layer
        :param module: The expert module the hook is attached to
        :param args: The expert's forward arguments
        :param output: The expert's output for the current batch
        """
        if moe_name not in self._moe_stats:
            logger.warning(
                f"Attempted to calibrate layer {moe_name} which was never "
                "initialized or has already been finalized"
            )
            return

        if isinstance(output, tuple):
            output = output[0]
        self._expert_outputs[moe_name][expert_idx] = output.detach()

    @torch.no_grad()
    def experts_block_pre_hook(
        self,
        moe_name: str,
        moe: torch.nn.Module,
        module: torch.nn.Module,
        args: tuple,
    ):
        """
        Rewrite the block's routing to top-(k+1) so the block's forward
        evaluates the promoted expert.

        Appends the expert each token would promote on a deletion as one
        extra slot with zero mixture weight: the block evaluates it
        alongside the routed experts (exactly ``k+1`` expert evaluations per
        token), while its output is unchanged up to float rounding (the
        zero-weight slot contributes nothing; only the experts' GEMM batch
        sizes change). Does nothing under the other damage criteria, when
        every expert is selected, or when calibrating all experts (the
        promoted expert's output is then already computed).

        :param moe_name: Name of the MoE layer the block belongs to
        :param moe: The MoE layer the hooked experts block belongs to
        :param module: The experts block the hook is attached to
        :param args: The block's forward arguments, where ``args[0]`` is the
            block input, and ``args[1]`` and ``args[2]`` are the router's
            top-k indices and weights
        :return: the rewritten forward arguments with the refill slot
            appended, or ``None`` to leave them untouched
        """
        if moe_name not in self._moe_stats:
            logger.warning(
                f"Attempted to calibrate layer {moe_name} which was never "
                "initialized or has already been finalized"
            )
            return

        topk_indices: torch.Tensor = args[1]
        top_k = topk_indices.shape[1]
        if (
            len(args) < 3
            or self._moe_config.num_experts <= top_k
            or get_calibrate_all_experts_flag()
        ):
            return

        hidden_states: torch.Tensor = args[0]
        experts, router = get_experts_router(moe_name, moe)

        # recompute the full score vector (unselected experts included),
        # exactly as experts_block_hook does
        logits = F.linear(
            hidden_states.to(self.precision),
            router.weight.to(device=hidden_states.device, dtype=self.precision),
        )
        scores = _apply_score_function(logits, self._moe_config.score_function)

        # the expert each token would promote on a deletion: the
        # highest-ranked unselected expert by the router's selection rule
        selection_scores = scores
        bias = getattr(router, "e_score_correction_bias", None)
        if not isinstance(bias, torch.Tensor):
            bias = getattr(moe, "e_score_correction_bias", None)
        if isinstance(bias, torch.Tensor):
            selection_scores = selection_scores + bias.to(selection_scores)
        selected = torch.zeros_like(scores, dtype=torch.bool)
        selected.scatter_(1, topk_indices.to(torch.long), True)
        promoted = selection_scores.masked_fill(selected, -float("inf")).argmax(dim=-1)

        # tokens whose promoted expert no longer exists (already pruned away)
        # cannot be routed to it; duplicate one of their routed experts in
        # the refill slot instead -- a zero-weight no-op which
        # experts_block_hook ignores for those tokens
        num_module_experts = getattr(experts, "num_experts", len(experts))
        safe_promoted = torch.where(
            promoted < num_module_experts, promoted, topk_indices[:, 0]
        ).to(topk_indices.dtype)

        # stash the router's true top-k for experts_block_hook, which sees
        # the rewritten (k+1)-slot indices
        self._refill_slots[moe_name] = top_k

        # the refill slot's zero mixture weight keeps the block's output
        # unchanged up to float rounding from the experts' GEMM batch sizes
        topk_weights: torch.Tensor = args[2]
        refill_weights = torch.zeros_like(topk_weights[:, :1])
        return (
            args[0],
            torch.cat([topk_indices, safe_promoted.unsqueeze(1)], dim=1),
            torch.cat([topk_weights, refill_weights], dim=1),
            *args[3:],
        )

    @torch.no_grad()
    def experts_block_hook(
        self,
        moe_name: str,
        moe: torch.nn.Module,
        module: torch.nn.Module,
        args: tuple,
        output: torch.Tensor,
    ):
        """
        Accumulate the deletion damage of every routed (token, expert) pair.

        Recomputes the router scores for the batch from the router's linear
        projection of the block input, so that the scores of unselected
        experts are available; renormalizes the selected scores into mixture
        weights and, under the refill criterion, determines the expert each
        token would promote on a deletion (whose output the block's forward
        already evaluated, since :meth:`experts_block_pre_hook` routed it as
        the zero-weight top-(k+1)th slot). Then forms the consensus output
        of each token from the recorded expert outputs, and accumulates each
        pair's squared damage and count into the layer's statistics. Resets
        the per-batch output buffers afterwards.

        :param moe_name: Name of the MoE layer the block belongs to
        :param moe: The MoE layer the hooked experts block belongs to
        :param module: The experts block the hook is attached to
        :param args: The block's forward arguments, where ``args[0]`` is the
            block input, and ``args[1]`` and ``args[2]`` are the router's
            top-k indices and weights (plus the pre-hook's appended refill
            slot, when it injected one)
        :param output: The block's output for the current batch
        """
        if moe_name not in self._moe_stats:
            logger.warning(
                f"Attempted to calibrate layer {moe_name} which was never "
                "initialized or has already been finalized"
            )
            return

        hidden_states: torch.Tensor = args[0]
        topk_indices_full: torch.Tensor = args[1].to(torch.long)
        num_tokens = topk_indices_full.shape[0]
        num_experts = self._moe_config.num_experts
        hidden_dim = hidden_states.shape[-1]
        expert_outputs = self._expert_outputs[moe_name]

        # the pre-hook appends the promoted expert as one extra zero-weight
        # slot when it injects the refill evaluation; the router's true
        # top-k, stashed by the pre-hook, splits the slots back apart
        injected_k = self._refill_slots.pop(moe_name, None)
        if injected_k is None:
            top_k = topk_indices_full.shape[1]
        else:
            top_k = injected_k
        topk_indices = topk_indices_full[:, :top_k]

        # -- routing context --------------------------------------------------
        # recompute the full score vector (unselected experts included) from
        # the router's linear projection of the block input, which is what
        # the router itself consumed
        experts, router = get_experts_router(moe_name, moe)
        logits = F.linear(
            hidden_states.to(self.precision),
            router.weight.to(device=hidden_states.device, dtype=self.precision),
        )
        scores = _apply_score_function(logits, self._moe_config.score_function)

        # renormalized mixture weights over the selected experts: the damage
        # formula models the normalized mixture, so the selected unmodified
        # scores are renormalized (paper appendix A.4.3)
        selected_scores = scores.gather(1, topk_indices)
        score_sum = selected_scores.sum(dim=-1)
        score_sum = score_sum.clamp_min(_SCORE_SUM_CLAMP)
        weights = selected_scores / score_sum.unsqueeze(-1)

        # -- refill context (Assumption 1 of the paper) -----------------------
        # the rank-(top_k + 1) expert each token would promote on a deletion,
        # with pseudo-weight s_r / sum of selected scores
        refill_weights: torch.Tensor | None = None
        refill_outputs: torch.Tensor | None = None
        if self.criterion == "refill" and num_experts > top_k:
            selection_scores = scores
            # the correction bias steers selection only; it is not added to
            # the mixture weights, and some architectures (e.g. Hy3) place
            # it on the MoE block rather than the router
            bias = getattr(router, "e_score_correction_bias", None)
            if not isinstance(bias, torch.Tensor):
                bias = getattr(moe, "e_score_correction_bias", None)
            if isinstance(bias, torch.Tensor):
                selection_scores = selection_scores + bias.to(selection_scores)

            selected = torch.zeros_like(scores, dtype=torch.bool)
            selected.scatter_(1, topk_indices, True)
            promoted = selection_scores.masked_fill(selected, -float("inf")).argmax(
                dim=-1
            )
            refill_weights = (
                scores.gather(1, promoted.unsqueeze(1)).squeeze(1) / score_sum
            )

            refill_outputs = hidden_states.new_zeros(num_tokens, hidden_dim)
            if injected_k is not None:
                # the promoted experts ran as the block's top-(k+1)th slot,
                # so their outputs are part of the recorded ones: read them
                # back from the refill-slot rows of each expert's output,
                # which LinearExperts2D lays out slot-major per expert
                for expert_idx, expert_output in expert_outputs.items():
                    slots, tokens = (topk_indices_full.T == expert_idx).nonzero(
                        as_tuple=True
                    )
                    is_refill = slots == top_k
                    if is_refill.any():
                        refill_outputs[tokens[is_refill]] = expert_output[is_refill]
                # tokens whose promoted expert no longer exists were routed
                # to a duplicate routed expert in the refill slot; they get
                # no refill output, like under calibrate-all execution
                num_module_experts = getattr(experts, "num_experts", len(experts))
                refill_outputs[promoted >= num_module_experts] = 0
            elif get_calibrate_all_experts_flag():
                # every expert already ran on every token
                for expert_idx, expert_output in expert_outputs.items():
                    tokens = promoted == expert_idx
                    refill_outputs[tokens] = expert_output[tokens]
            else:
                # unreachable in practice: the pre-hook injects the refill
                # slot whenever the refill criterion runs sparsely
                raise RuntimeError(
                    f"Layer {moe_name}: the refill expert evaluation was not "
                    "injected into the experts block forward by "
                    "experts_block_pre_hook"
                )

        # -- consensus ---------------------------------------------------------
        # the original routed mixture output of each token,
        # c = sum_i w_i * f_i over the selected experts
        consensus = torch.zeros(
            num_tokens, hidden_dim, dtype=self.precision, device=hidden_states.device
        )
        calibrate_all = get_calibrate_all_experts_flag()
        for expert_idx, expert_output in expert_outputs.items():
            if calibrate_all:
                # every expert ran on every token, so outputs are token-indexed
                tokens, slots = (topk_indices == expert_idx).nonzero(as_tuple=True)
                contributions = weights[tokens, slots].unsqueeze(-1) * expert_output[
                    tokens
                ].to(self.precision)
            elif injected_k is not None:
                # experts ran on their routed and refill rows, in the (slot,
                # token) order of LinearExperts2D's torch.where scatter
                slots, tokens = (topk_indices_full.T == expert_idx).nonzero(
                    as_tuple=True
                )
                is_routed = slots < top_k
                tokens, slots = tokens[is_routed], slots[is_routed]
                contributions = (
                    weights[tokens, slots].unsqueeze(-1)
                    * (expert_output.to(self.precision)[is_routed])
                )
            else:
                # experts ran on their routed tokens only, in the (slot,
                # token) order of LinearExperts2D's torch.where scatter
                slots, tokens = (topk_indices.T == expert_idx).nonzero(as_tuple=True)
                contributions = weights[tokens, slots].unsqueeze(-1) * expert_output.to(
                    self.precision
                )
            consensus.index_add_(0, tokens, contributions)

        # -- damage accumulation ------------------------------------------------
        stats = self._moe_stats[moe_name]
        for expert_idx, expert_output in expert_outputs.items():
            if calibrate_all:
                tokens, slots = (topk_indices == expert_idx).nonzero(as_tuple=True)
                expert_output = expert_output[tokens]
            elif injected_k is not None:
                slots, tokens = (topk_indices_full.T == expert_idx).nonzero(
                    as_tuple=True
                )
                is_routed = slots < top_k
                tokens, slots = tokens[is_routed], slots[is_routed]
                expert_output = expert_output[is_routed]
            else:
                slots, tokens = (topk_indices.T == expert_idx).nonzero(as_tuple=True)

            if expert_output.shape[0] == 0:
                continue

            pair_weights = weights[tokens, slots]
            residuals = expert_output.to(self.precision) - consensus[tokens]
            if refill_weights is not None:
                pair_refill_weights = refill_weights[tokens]
                pair_refill_residuals = (
                    refill_outputs[tokens].to(self.precision) - consensus[tokens]
                )
            else:
                pair_refill_weights = None
                pair_refill_residuals = None

            damage = _token_damage(
                self.criterion,
                pair_weights,
                residuals,
                pair_refill_weights,
                pair_refill_residuals,
            )
            stats["sum_sq_damage"][expert_idx] += damage.pow(2).sum()
            stats["count"][expert_idx] += damage.shape[0]

        # reset the per-batch output buffers
        self._expert_outputs[moe_name] = {}

    def on_finalize(self, state: State, **kwargs) -> bool:
        ret = super().on_finalize(state, **kwargs)
        self._expert_outputs.clear()
        self._refill_slots.clear()
        return ret

    def _estimate_batch_scratch(
        self, module: torch.nn.Module, moe_name: str, num_tokens: int
    ) -> int:
        """
        Estimate the full expert outputs recorded for every (token, expert)
        evaluation -- one extra zero-weight slot when the refill criterion
        routes the promoted expert through the block's forward -- and the fp32
        router scores, consensus, and refill outputs computed from them

        :param module: the MoE layer module the buffers are recorded for
        :param moe_name: name of the MoE layer
        :param num_tokens: number of calibration tokens, including padding
        :return: scratch bytes
        """
        config = self._moe_config
        calibrate_all = get_calibrate_all_experts_flag()
        # the refill criterion appends the promoted expert as one extra
        # slot, unless every expert already ran on every token
        slots = self._experts_run_per_token() + (
            1
            if (
                self.criterion == "refill"
                and not calibrate_all
                and config.num_experts > config.num_experts_per_tok
            )
            else 0
        )
        with disable_onloading():
            parameter = next(module.parameters(), None)
        itemsize = (
            parameter.dtype.itemsize
            if parameter is not None
            else self.precision.itemsize
        )

        outputs = num_tokens * slots * config.hidden_dim * itemsize
        # the router logits and scores cover every expert, and the consensus
        # and refill outputs cover the hidden dimension
        fp32 = (
            num_tokens
            * (2 * config.num_experts + 2 * config.hidden_dim)
            * self.precision.itemsize
        )
        return outputs + fp32
