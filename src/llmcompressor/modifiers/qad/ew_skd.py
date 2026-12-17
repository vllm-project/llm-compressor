# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Entropy-Weighted Scale Knowledge Distillation (EW-SKD).

Lightweight, offline post-quantization calibration that mitigates reasoning
token inflation ("overthinking") after low-bit quantization by aligning the
student's output distribution to cached teacher Top-K log-probabilities (plus
a collapsed tail bucket ``log_rest``) while up-weighting high-entropy token
positions.

Compared to uniform KL distillation:
- Decouples teacher inference from student calibration via an offline
  :class:`TopKTeacherCache`, avoiding co-locating a full teacher model with
  the student during training.
- Uses chunked ``lm_head`` backward passes so full-vocabulary logits are never
  materialized for an entire sequence batch at once.
- Applies a normalized high-entropy weighting schedule (opt-in via
  ``entropy_weight > 0``) that focuses gradient updates on uncertain branching
  positions while keeping the expected weight at ``1.0`` so existing learning
  rates remain valid.
- Optionally restricts the up-weighting to a boolean ``scope_mask`` (for
  example, tokens inside ``<think>...</think>`` spans) while preserving a unit
  baseline weight outside the scope.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn

__all__ = [
    "EWScaleKDConfig",
    "TopKTeacherCache",
    "calibrate_entropy_threshold",
    "collect_trainable_parameters",
    "compute_teacher_entropy",
    "entropy_weighted_scale_kd",
    "entropy_weights",
    "kl_topk_loss",
]


def kl_topk_loss(
    top_logprobs: torch.Tensor,
    top_indices: torch.Tensor,
    log_rest: torch.Tensor,
    student_logprobs: torch.Tensor,
) -> torch.Tensor:
    """
    Compute differentiable Top-K + tail-bucket KL divergence
    ``KL(teacher || student)`` per token position.

    When ``K == vocab_size`` and ``log_rest`` is ``-inf``, this matches the
    exact full-vocabulary KL divergence up to floating-point precision.

    :param top_logprobs: teacher log-probabilities for the top-K tokens,
        shape ``[T, K]``.
    :param top_indices: vocabulary indices for the top-K tokens, shape ``[T, K]``.
    :param log_rest: log of the remaining teacher probability mass outside the
        top-K tokens, shape ``[T]`` (``-inf`` when no tail mass remains).
    :param student_logprobs: student log-probabilities over the full vocabulary,
        shape ``[T, V]``.
    :return: per-position KL divergence tensor of shape ``[T]``.
    """
    tv = top_logprobs.float()
    ti = top_indices.long()
    lr = log_rest.float()
    slp = student_logprobs.float()

    kl_top = (tv.exp() * (tv - slp.gather(1, ti))).sum(dim=-1)

    masked_slp = slp.scatter(1, ti, float("-inf"))
    student_rest = torch.logsumexp(masked_slp, dim=-1)

    has_rest = (~torch.isneginf(lr)) & (~torch.isneginf(student_rest))
    safe_lr = torch.where(has_rest, lr, torch.zeros_like(lr))
    safe_sr = torch.where(has_rest, student_rest, torch.zeros_like(student_rest))
    w_rest = torch.where(has_rest, safe_lr.exp(), torch.zeros_like(lr))

    return kl_top + w_rest * (safe_lr - safe_sr)


def compute_teacher_entropy(
    top_logprobs: torch.Tensor,
    log_rest: torch.Tensor,
) -> torch.Tensor:
    """
    Compute per-position Shannon entropy from cached Top-K log-probabilities
    and the collapsed tail bucket ``log_rest``.

    :param top_logprobs: teacher top-K log-probabilities, shape ``[T, K]``.
    :param log_rest: log of remaining tail probability mass, shape ``[T]``.
    :return: per-position entropy tensor of shape ``[T]`` in nats.
    """
    tv = top_logprobs.float()
    lr = log_rest.float()

    p_top = tv.exp()
    ent_top = -(p_top * tv).sum(dim=-1)

    has_rest = ~torch.isneginf(lr)
    safe_lr = torch.where(has_rest, lr, torch.zeros_like(lr))
    p_rest = torch.where(has_rest, safe_lr.exp(), torch.zeros_like(lr))
    return ent_top - p_rest * safe_lr


def calibrate_entropy_threshold(
    entropy: torch.Tensor,
    quantile: float = 0.8,
) -> float:
    """
    Calibrate the entropy threshold ``tau`` at the requested quantile of a
    teacher entropy distribution (default ``0.8``, i.e. top 20% positions).

    :param entropy: 1D tensor of teacher entropies in nats.
    :param quantile: quantile in ``[0.0, 1.0]``.
    :return: scalar threshold value.
    """
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")
    if entropy.numel() == 0:
        raise ValueError("entropy tensor must be non-empty")
    return float(torch.quantile(entropy.float().reshape(-1), quantile).item())


def entropy_weights(
    entropy: torch.Tensor,
    entropy_weight: float = 0.0,
    entropy_threshold: float = 1.42,
    high_entropy_fraction: float = 0.2,
    scope_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute normalized per-token weights for EW-SKD:

    ``w_t = (1 + alpha * I(H_t > tau and in_scope_t)) / (1 + f * alpha)``

    where ``alpha = entropy_weight``, ``tau = entropy_threshold``, and
    ``f = high_entropy_fraction`` (default ``0.2`` for ``p80`` thresholding).
    When ``entropy_weight == 0.0``, returns all ones.

    :param entropy: per-position teacher entropy, shape ``[T]``.
    :param entropy_weight: non-negative up-weighting coefficient ``alpha``.
    :param entropy_threshold: entropy cutoff ``tau`` in nats.
    :param high_entropy_fraction: expected fraction of up-weighted tokens used
        to normalize the weight scale so ``E[w_t] ~= 1.0``.
    :param scope_mask: optional boolean mask of shape ``[T]`` restricting
        up-weighting (e.g. ``<think>`` span tokens). Positions outside the
        mask receive the unboosted baseline weight before normalization.
    :return: per-position weight tensor of shape ``[T]``.
    """
    if entropy_weight < 0.0:
        raise ValueError(f"entropy_weight must be >= 0, got {entropy_weight}")
    if not 0.0 <= high_entropy_fraction <= 1.0:
        raise ValueError(
            f"high_entropy_fraction must be in [0, 1], got {high_entropy_fraction}"
        )

    ent = entropy.float()
    if entropy_weight == 0.0:
        return torch.ones_like(ent)

    is_high = ent > entropy_threshold
    if scope_mask is not None:
        is_high = is_high & scope_mask.to(device=ent.device, dtype=torch.bool)

    raw = torch.where(is_high, 1.0 + entropy_weight, torch.ones_like(ent))
    denom = 1.0 + high_entropy_fraction * entropy_weight
    return raw / denom


@dataclass
class TopKTeacherCache:
    """
    Offline cache of teacher Top-K log-probabilities and collapsed tail mass
    for flattened calibration token positions.

    :param top_logprobs: tensor of shape ``[N, K]`` (log-probabilities).
    :param top_indices: tensor of shape ``[N, K]`` (vocabulary token ids).
    :param log_rest: tensor of shape ``[N]`` (log of remaining mass, or ``-inf``).
    """

    top_logprobs: torch.Tensor
    top_indices: torch.Tensor
    log_rest: torch.Tensor

    def __post_init__(self) -> None:
        if self.top_logprobs.ndim != 2 or self.top_indices.ndim != 2:
            raise ValueError("top_logprobs and top_indices must be 2D [N, K]")
        if self.top_logprobs.shape != self.top_indices.shape:
            raise ValueError("top_logprobs and top_indices must have the same shape")
        if (
            self.log_rest.ndim != 1
            or self.log_rest.shape[0] != self.top_logprobs.shape[0]
        ):
            raise ValueError("log_rest must be 1D with length matching N")

    def __len__(self) -> int:
        return int(self.top_logprobs.shape[0])

    @classmethod
    def from_logits(cls, logits: torch.Tensor, top_k: int = 128) -> "TopKTeacherCache":
        """
        Build a :class:`TopKTeacherCache` from raw teacher logits of shape
        ``[N, V]``.

        :param logits: teacher logits tensor of shape ``[N, V]``.
        :param top_k: number of top vocabulary entries to retain per position.
        :return: populated cache stored on CPU.
        """
        if logits.ndim != 2:
            raise ValueError(f"logits must be 2D [N, V], got shape {logits.shape}")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        logp = torch.log_softmax(logits.float(), dim=-1)
        k = min(top_k, logp.shape[-1])
        topv, topi = torch.topk(logp, k=k, dim=-1)

        if k == logp.shape[-1]:
            log_rest = torch.full(
                (logp.shape[0],), float("-inf"), dtype=torch.float32, device=logp.device
            )
        else:
            masked = logp.scatter(1, topi, float("-inf"))
            log_rest = torch.logsumexp(masked, dim=-1)

        return cls(
            top_logprobs=topv.detach().cpu(),
            top_indices=topi.detach().to(torch.int32).cpu(),
            log_rest=log_rest.detach().cpu(),
        )

    def slice_topk(
        self,
        offset: int,
        length: int,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(top_logprobs, top_indices, log_rest)`` for a slice."""
        end = offset + length
        if offset < 0 or end > len(self):
            raise IndexError(
                f"slice [{offset}:{end}] out of range for cache of size {len(self)}"
            )
        tv = self.top_logprobs[offset:end]
        ti = self.top_indices[offset:end]
        lr = self.log_rest[offset:end]
        if device is not None:
            tv = tv.to(device=device, non_blocking=True)
            ti = ti.to(device=device, non_blocking=True)
            lr = lr.to(device=device, non_blocking=True)
        return tv, ti, lr

    def save(self, path: str | Path) -> None:
        """Persist the cache tensors to ``path`` using ``safetensors`` or ``torch``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "top_logprobs": self.top_logprobs.contiguous().cpu(),
            "top_indices": self.top_indices.contiguous().cpu(),
            "log_rest": self.log_rest.contiguous().cpu(),
        }
        if target.suffix == ".safetensors":
            from safetensors.torch import save_file

            save_file(payload, str(target))
        else:
            torch.save(payload, target)

    @classmethod
    def load(cls, path: str | Path) -> "TopKTeacherCache":
        """Load a cache previously written by :meth:`save`."""
        target = Path(path)
        if target.suffix == ".safetensors":
            from safetensors.torch import load_file

            data = load_file(str(target))
        else:
            data = torch.load(target, map_location="cpu", weights_only=True)
        return cls(
            top_logprobs=data["top_logprobs"],
            top_indices=data["top_indices"],
            log_rest=data["log_rest"],
        )


def collect_trainable_parameters(
    model: nn.Module,
    trainable: Iterable[str] = ("scales",),
) -> list[nn.Parameter]:
    """
    Freeze all parameters on ``model`` and enable gradients only on floating-point
    parameters matching ``trainable`` groups:

    - ``"scales"``: parameter names ending with ``"scale"`` or ``"scales"``
      (e.g. ``compressed-tensors`` ``weight_scale`` parameters).
    - ``"norms"``: parameters belonging to modules whose name contains ``"norm"``.

    Integer quantization codes and all other weights remain strictly frozen.

    :param model: quantized student module.
    :param trainable: iterable of allowed parameter group names.
    :return: list of trainable parameters with ``requires_grad == True``.
    """
    groups = set(trainable)
    unknown = groups - {"scales", "norms"}
    if unknown:
        raise ValueError(f"Unsupported trainable groups: {sorted(unknown)}")

    for param in model.parameters():
        param.requires_grad_(False)

    selected: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.is_floating_point():
            continue
        leaf = name.rsplit(".", 1)[-1].lower()
        is_scale = "scales" in groups and leaf.endswith(("scale", "scales"))
        is_norm = "norms" in groups and "norm" in name.lower()
        if is_scale or is_norm:
            param.requires_grad_(True)
            selected.append(param)
    return selected


@dataclass
class EWScaleKDConfig:
    """Configuration for :func:`entropy_weighted_scale_kd`."""

    num_steps: int = 60
    lr: float = 1e-4
    weight_decay: float = 0.0
    chunk_size: int = 128
    entropy_weight: float = 0.0
    entropy_threshold: float | None = None
    entropy_quantile: float = 0.8
    max_grad_norm: float | None = 1.0
    trainable: tuple[str, ...] = field(default=("scales",))


def _resolve_io_devices(student: nn.Module) -> tuple[torch.device, torch.device]:
    """Infer input and ``lm_head`` output devices for single- or multi-device models."""
    in_emb = student.get_input_embeddings()
    out_emb = student.get_output_embeddings()
    in_dev = (
        in_emb.weight.device
        if in_emb is not None and hasattr(in_emb, "weight")
        else next(student.parameters()).device
    )
    out_dev = (
        out_emb.weight.device
        if out_emb is not None and hasattr(out_emb, "weight")
        else in_dev
    )
    return in_dev, out_dev


def _forward_and_step(
    student: nn.Module,
    batch_rows: Sequence[tuple[Sequence[int], int, int]],
    cache: TopKTeacherCache,
    chunk_size: int,
    entropy_weight: float,
    entropy_threshold: float,
    high_entropy_fraction: float,
    in_device: torch.device,
    out_device: torch.device,
    backward: bool,
    scope_masks: Sequence[torch.Tensor] | None = None,
) -> float:
    """Run one chunked-vocab forward (and optional backward) pass and return mean KL."""
    max_len = max(len(r) for r, _, _ in batch_rows)
    input_ids = torch.zeros((len(batch_rows), max_len), dtype=torch.long)
    slices: list[tuple[int, slice]] = []
    tv_parts, ti_parts, lr_parts, mask_parts = [], [], [], []

    for idx, (tokens, start, cache_offset) in enumerate(batch_rows):
        if start < 1 or start >= len(tokens):
            raise ValueError(
                f"start={start} must satisfy 1 <= start < len(tokens)={len(tokens)}"
            )
        input_ids[idx, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        n_target = len(tokens) - start
        slices.append((idx, slice(start - 1, len(tokens) - 1)))
        tv, ti, lr = cache.slice_topk(cache_offset, n_target, device=out_device)
        tv_parts.append(tv)
        ti_parts.append(ti)
        lr_parts.append(lr)
        if scope_masks is not None:
            m = scope_masks[idx]
            if m.numel() != n_target:
                raise ValueError(
                    f"scope_mask length {m.numel()} != target tokens {n_target}"
                )
            mask_parts.append(m.to(device=out_device, dtype=torch.bool).reshape(-1))

    input_ids = input_ids.to(in_device)
    topv = torch.cat(tv_parts, dim=0)
    topi = torch.cat(ti_parts, dim=0)
    log_rest = torch.cat(lr_parts, dim=0)
    flat_mask = torch.cat(mask_parts, dim=0) if mask_parts else None
    norm = int(topv.shape[0])

    lm_head = student.get_output_embeddings()
    if lm_head is None:
        raise ValueError("student model must implement get_output_embeddings()")

    base_model = getattr(student, "base_model", student)
    total_kl = torch.zeros((), dtype=torch.float64, device=out_device)

    with torch.set_grad_enabled(backward):
        outputs = base_model(input_ids=input_ids)
        if isinstance(outputs, torch.Tensor):
            hidden = outputs
        elif hasattr(outputs, "last_hidden_state"):
            hidden = outputs.last_hidden_state
        else:
            hidden = outputs[0]
        hidden = torch.cat([hidden[b, sl] for b, sl in slices], dim=0).to(out_device)
        hd = hidden.detach().requires_grad_(backward)

        for a in range(0, hd.shape[0], chunk_size):
            b = min(a + chunk_size, hd.shape[0])
            student_logp = torch.log_softmax(lm_head(hd[a:b]).float(), dim=-1)
            kl = kl_topk_loss(topv[a:b], topi[a:b], log_rest[a:b], student_logp)
            total_kl += kl.detach().sum().double()
            if backward:
                if entropy_weight > 0.0:
                    ent = compute_teacher_entropy(topv[a:b], log_rest[a:b])
                    chunk_mask = flat_mask[a:b] if flat_mask is not None else None
                    w = entropy_weights(
                        ent,
                        entropy_weight=entropy_weight,
                        entropy_threshold=entropy_threshold,
                        high_entropy_fraction=high_entropy_fraction,
                        scope_mask=chunk_mask,
                    )
                    loss = (kl * w).sum() / norm
                else:
                    loss = kl.sum() / norm
                loss.backward()

        if backward:
            hidden.backward(hd.grad)

    return float(total_kl.item() / max(1, norm))


def entropy_weighted_scale_kd(
    student: nn.Module,
    sequences: Sequence[tuple[Sequence[int], int, int]],
    teacher_cache: TopKTeacherCache,
    config: EWScaleKDConfig | None = None,
    scope_masks: Sequence[torch.Tensor] | None = None,
) -> dict[str, object]:
    """
    Run offline (entropy-weighted) Top-K KL scale calibration on a quantized
    student model using a pre-computed :class:`TopKTeacherCache`.

    :param student: causal LM with ``get_input_embeddings()``,
        ``get_output_embeddings()``, and ``base_model`` (returning hidden states).
    :param sequences: list of ``(token_ids, start, cache_offset)`` tuples, where
        ``start >= 1`` is the first target token predicted from ``start - 1`` and
        ``cache_offset`` indexes into ``teacher_cache``.
    :param teacher_cache: offline teacher Top-K logprob cache.
    :param config: optional :class:`EWScaleKDConfig`.
    :param scope_masks: optional per-sequence boolean masks of length
        ``len(token_ids) - start`` restricting entropy up-weighting (e.g.
        ``<think>`` span tokens).
    :return: dictionary with ``initial_kl``, ``final_kl``,
        ``entropy_threshold``, ``num_steps``, ``num_trainable_params``, and
        ``kl_history``.
    """
    cfg = config or EWScaleKDConfig()
    if not sequences:
        raise ValueError("sequences must be non-empty")

    params = collect_trainable_parameters(student, cfg.trainable)
    if not params:
        raise ValueError(
            f"No floating-point trainable parameters found for "
            f"trainable={cfg.trainable}"
        )

    high_frac = max(0.0, min(1.0, 1.0 - cfg.entropy_quantile))
    if cfg.entropy_threshold is not None:
        tau = float(cfg.entropy_threshold)
    else:
        all_ent = compute_teacher_entropy(
            teacher_cache.top_logprobs, teacher_cache.log_rest
        )
        tau = calibrate_entropy_threshold(all_ent, quantile=cfg.entropy_quantile)

    in_dev, out_dev = _resolve_io_devices(student)
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    was_training = student.training
    student.eval()
    try:
        initial_kl = _forward_and_step(
            student,
            sequences,
            teacher_cache,
            cfg.chunk_size,
            cfg.entropy_weight,
            tau,
            high_frac,
            in_dev,
            out_dev,
            backward=False,
            scope_masks=scope_masks,
        )

        kl_history: list[float] = []
        for _ in range(cfg.num_steps):
            optimizer.zero_grad(set_to_none=True)
            step_kl = _forward_and_step(
                student,
                sequences,
                teacher_cache,
                cfg.chunk_size,
                cfg.entropy_weight,
                tau,
                high_frac,
                in_dev,
                out_dev,
                backward=True,
                scope_masks=scope_masks,
            )
            if cfg.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            kl_history.append(step_kl)

        final_kl = _forward_and_step(
            student,
            sequences,
            teacher_cache,
            cfg.chunk_size,
            cfg.entropy_weight,
            tau,
            high_frac,
            in_dev,
            out_dev,
            backward=False,
            scope_masks=scope_masks,
        )
    finally:
        student.train(was_training)

    return {
        "initial_kl": initial_kl,
        "final_kl": final_kl,
        "entropy_threshold": tau,
        "num_steps": cfg.num_steps,
        "num_trainable_params": sum(p.numel() for p in params),
        "kl_history": kl_history,
    }
