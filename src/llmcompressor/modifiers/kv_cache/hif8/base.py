"""Compute static HiFloat8 (HiF8) scales for the latents of sparse MLA layers.

The sparse attention (DSA) path on Ascend 950 stores two latents in HiFloat8,
each governed by one static per-tensor FLOAT32 scale:

* ``fa_k.scale`` -- the NoPE KV latent (``kv_a_layernorm`` output,
  ``kv_lora_rank`` channels), which is the KV cache of the layer.
* ``fa_q.scale`` -- the absorbed query latent (``q_a_layernorm`` output,
  ``q_lora_rank`` channels), quantized on the fly before the sparse attention
  operator.

The HiF8 cast only supports a per-tensor scale, so one value covers the whole
latent tensor. The checkpoint stores the *descale* value,

    scale = absmax / HIF8_MAX   (HIF8_MAX = 32768), FLOAT32, per tensor,

which the inference side reciprocates before casting to HiF8. This module only
computes and writes those two scales; the element cast happens at inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from compressed_tensors.distributed import is_distributed
from loguru import logger
from pydantic import PrivateAttr
from torch.nn import Module

from llmcompressor.core import State
from llmcompressor.modifiers import Modifier

__all__ = ["Hif8KVScaleModifier", "HIF8_MAX", "FA_Q_SCALE", "FA_K_SCALE"]

# HiF8 (HiFloat8) largest finite magnitude. A static scale maps the observed
# absmax onto this value so the full HiF8 dynamic range is used.
HIF8_MAX = 32768.0

# Names of the submodules that hold the scales. Each is a plain ``nn.Module``
# with a single FLOAT32 ``scale`` buffer, so ``save_pretrained`` serializes
# ``<attention>.fa_q.scale`` and ``<attention>.fa_k.scale``.
FA_Q_SCALE = "fa_q"
FA_K_SCALE = "fa_k"
_SCALE_BUFFER = "scale"

# The MLA projection whose output feeds the cached NoPE KV latent, and the
# RMSNorms applied to the two latents right before they are consumed.
_KV_PROJECTIONS = ("kv_a_proj_with_mqa", "kv_a_proj")
_KV_LAYERNORM = "kv_a_layernorm"
_Q_PROJECTION = "q_a_proj"
_Q_LAYERNORM = "q_a_layernorm"


@dataclass(frozen=True)
class _Latent:
    """One quantized latent of a sparse MLA layer.

    :param attention: the attention module that owns the latent
    :param source: the module whose forward output is the quantized latent
    :param kind: ``"q"`` or ``"k"``
    :param dim: number of latent channels
    """

    attention: Module
    source: Module
    kind: str
    dim: int


def _first_known(*values: int | None) -> int | None:
    return next((value for value in values if value is not None), None)


def _normalized_dim(norm: Module | None) -> int | None:
    """The number of channels ``norm`` normalizes, when it can be read."""
    shape = getattr(norm, "normalized_shape", None)
    if shape is not None:
        return int(shape[-1])
    weight = getattr(norm, "weight", None)
    return weight.numel() if weight is not None else None


def _find_latents(
    model: Module, kv_dim: int | None, q_dim: int | None
) -> list[_Latent]:
    """Find the quantized Q and KV latents of every sparse MLA layer in ``model``.

    Sparse MLA layers are recognized by their KV projection. The KV latent is
    the RMSNorm-ed NoPE slice of that projection's output, so the norm is hooked
    when the model has one; a model without the norm caches the raw projection
    output, which is then the measured domain.
    """
    latents: list[_Latent] = []
    seen: set[Module] = set()
    for name, module in model.named_modules():
        if not name.endswith(_KV_PROJECTIONS):
            continue
        # ``prefix`` is empty when the attention module is the model itself.
        prefix = name.rpartition(".")[0]
        attention = model.get_submodule(prefix) if prefix else model
        if attention in seen:
            continue
        seen.add(attention)

        kv_norm = getattr(attention, _KV_LAYERNORM, None)
        if not isinstance(kv_norm, Module):
            kv_norm = None
        channels = _first_known(
            kv_dim,
            getattr(attention, "kv_lora_rank", None),
            _normalized_dim(kv_norm),
        )
        if channels is None:
            logger.warning(
                f"Cannot infer the KV latent dimension of {prefix or name}. Set "
                "`kv_latent_dim` on Hif8KVScaleModifier to include this layer."
            )
        else:
            latents.append(
                _Latent(
                    attention, kv_norm if kv_norm is not None else module, "k", channels
                )
            )

        # A model without a query norm does not quantize the query latent.
        q_norm = getattr(attention, _Q_LAYERNORM, None)
        if not isinstance(q_norm, Module):
            continue
        channels = _first_known(
            q_dim,
            _normalized_dim(q_norm),
            getattr(getattr(attention, _Q_PROJECTION, None), "out_features", None),
        )
        if channels is None:
            logger.warning(
                f"Cannot infer the Q latent dimension of {prefix or name}. Set "
                "`q_latent_dim` on Hif8KVScaleModifier to include this layer."
            )
            continue
        latents.append(_Latent(attention, q_norm, "q", channels))

    return latents


def _register_scale(attention: Module, name: str, scale: torch.Tensor) -> None:
    """Register ``scale`` as the buffer ``<attention>.<name>.scale``."""
    holder = getattr(attention, name, None)
    if not isinstance(holder, Module):
        holder = Module()
        attention.add_module(name, holder)
    # ``register_buffer`` replaces a buffer registered by an earlier calibration.
    holder.register_buffer(_SCALE_BUFFER, scale)


class Hif8KVScaleModifier(Modifier):
    """Collect static HiF8 scales for the Q/K latents of sparse MLA layers.

    Forward hooks on each layer's ``q_a_layernorm`` and ``kv_a_layernorm`` track
    the per-tensor absmax of their outputs during calibration. In a distributed
    run, where the calibration data is sharded across ranks, the absmax is
    reduced across ranks with ``MAX`` when calibration ends. The scales are
    registered as FLOAT32 buffers before weights are compressed, so
    ``save_pretrained`` saves them untouched.

    The scales depend on activation ranges, so the modifier requires
    calibration data.

    :param kv_latent_dim: number of NoPE KV latent channels (``kv_lora_rank``).
        Inferred from each layer when omitted.
    :param q_latent_dim: number of absorbed query latent channels
        (``q_lora_rank``). Inferred from each layer when omitted.
    """

    requires_calibration_data: bool = True

    kv_latent_dim: int | None = None
    q_latent_dim: int | None = None

    _latents: list[_Latent] = PrivateAttr(default_factory=list)
    _absmax: dict[int, dict[str, torch.Tensor]] = PrivateAttr(default_factory=dict)

    def on_initialize(self, state: State, **kwargs) -> bool:
        self._latents = _find_latents(
            state.model, self.kv_latent_dim, self.q_latent_dim
        )
        if not self._latents:
            logger.warning(
                f"{type(self).__name__} found no sparse MLA layers; no scales will "
                "be computed."
            )
        # Always initialized: an uninitialized modifier makes the lifecycle
        # raise on its next event, and the modifier is a no-op without latents.
        return True

    def on_calibration_start(self, state: State, event, **kwargs):
        for latent in self._latents:
            self.register_hook(latent.source, self._make_hook(latent), "forward")
        logger.info(
            "Computing HiF8 scales: hooked {} latents in {} sparse MLA layers",
            len(self._latents),
            len({id(latent.attention) for latent in self._latents}),
        )

    def on_calibration_end(self, state: State, event, **kwargs):
        self.remove_hooks()
        self._sync_absmax()
        self._write_scales()

    def _sync_absmax(self) -> None:
        """All-reduce the running absmax across DDP ranks.

        Each rank only sees its shard of the calibration data, so the absmax
        collected on the rank that saves the checkpoint may be smaller than the
        absmax over all ranks. Every value above the saved absmax would then be
        clipped by the HiF8 cast without any error.
        """
        if not is_distributed():
            return
        for slot in self._absmax.values():
            for absmax in slot.values():
                dist.all_reduce(absmax, op=dist.ReduceOp.MAX)

    def _make_hook(self, latent: _Latent):
        def hook(_module, _inputs, output):
            if isinstance(output, (tuple, list)):
                output = output[0]
            if not isinstance(output, torch.Tensor) or output.shape[-1] < latent.dim:
                shape = (
                    tuple(output.shape)
                    if isinstance(output, torch.Tensor)
                    else type(output)
                )
                logger.warning(
                    "HiF8 {} latent has shape {}, expected at least {} channels in "
                    "the last dimension; skipping this output.",
                    latent.kind.upper(),
                    shape,
                    latent.dim,
                )
                return

            absmax = output.detach()[..., : latent.dim].to(torch.float32).abs().amax()
            # Reduce in float32 and keep the running maximum over all batches.
            slot = self._absmax.setdefault(id(latent.attention), {})
            previous = slot.get(latent.kind)
            slot[latent.kind] = (
                absmax if previous is None else torch.maximum(previous, absmax)
            )

        return hook

    def _write_scales(self) -> None:
        if not self._latents:
            return
        if not self._absmax:
            logger.warning(
                "No HiF8 scale was collected. Check that the recipe runs with a "
                "pipeline that forwards calibration data."
            )
            return

        tiny = torch.finfo(torch.float32).tiny
        written = 0
        for latent in self._latents:
            absmax = self._absmax.get(id(latent.attention), {}).get(latent.kind)
            if absmax is None:
                continue
            scale = (absmax / HIF8_MAX).clamp_min(tiny).reshape(1).cpu().contiguous()
            name = FA_Q_SCALE if latent.kind == "q" else FA_K_SCALE
            _register_scale(latent.attention, name, scale)
            written += 1

        logger.info("Wrote HiF8 scales for {} latents", written)
