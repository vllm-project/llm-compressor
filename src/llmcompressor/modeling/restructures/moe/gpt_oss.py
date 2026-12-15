import torch
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

from llmcompressor.modeling.restructures.moe.helpers import FusedExpertsProtocol
from llmcompressor.modeling.restructures.moe.linear_experts import (
    ExpertMLPWithGate,
    LinearExperts2D,
)
from llmcompressor.modeling.restructures.moe.pack_helpers import combine_gate_up


class GptOssExpertMLP(ExpertMLPWithGate):
    """
    gate and up occupy the even and odd columns of ``gate_up_proj`` rather than its
    halves, so the generic split would leave each projection holding a mix of both.
    """

    def copy_from_experts_module(self, experts: FusedExpertsProtocol, index: int):
        gate_up = experts.gate_up_proj[index]
        self.gate_proj.weight.copy_(gate_up[:, 0::2].T)
        self.up_proj.weight.copy_(gate_up[:, 1::2].T)
        self.down_proj.weight.copy_(experts.down_proj[index].T)

        gate_up_bias = experts.gate_up_proj_bias[index]
        self.gate_proj.bias.copy_(gate_up_bias[0::2])
        self.up_proj.bias.copy_(gate_up_bias[1::2])
        self.down_proj.bias.copy_(experts.down_proj_bias[index])

    def copy_to_experts_module(self, experts: FusedExpertsProtocol, index: int):
        """Inverse of :meth:`copy_from_experts_module` for interleaved GPT-OSS."""
        experts.gate_up_proj[index][:, 0::2].copy_(self.gate_proj.weight.T)
        experts.gate_up_proj[index][:, 1::2].copy_(self.up_proj.weight.T)
        experts.down_proj[index].copy_(self.down_proj.weight.T)
        self.copy_bias_to_experts_module(experts, index)

    def copy_bias_to_experts_module(
        self, experts: FusedExpertsProtocol, index: int
    ) -> None:
        experts.gate_up_proj_bias[index][0::2].copy_(self.gate_proj.bias)
        experts.gate_up_proj_bias[index][1::2].copy_(self.up_proj.bias)
        experts.down_proj_bias[index].copy_(self.down_proj.bias)


class GptOssLinearExperts(LinearExperts2D):
    is_concatenated = False
    is_transposed = True
    has_bias = True
    has_gate = True
    expert_cls_with_gate = GptOssExpertMLP

    # Fused qparams and compressed experts take the GptOssExperts layout, as
    # GptOssExpertMLP.copy_to_experts_module does for dense weights:
    # [E, in, out] with gate and up interleaved on the last dim.

    def _combine_gate_up(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return self._to_source_orientation(combine_gate_up(gate, up, interleave=True))

    def _to_source_orientation(self, tensor: torch.Tensor) -> torch.Tensor:
        # [E, out, in] -> [E, in, out]; per-expert scalars are left as they are
        if tensor.ndim == 3:
            return tensor.transpose(1, 2).contiguous()
        return tensor

    def _check_compressed_layout(self, keys: list[str], proj_name: str) -> None:
        # Packed tensors hold several values per element along ``in`` (and packed
        # zero points along ``out``), so they cannot be transposed or
        # interleaved element-wise.
        if "weight_packed" in keys:
            raise NotImplementedError(
                f"Cannot repack packed compressed {proj_name} of GPT-OSS, whose "
                "fused experts are transposed with gate and up interleaved. Save "
                "without `repack_moe`, or use an unpacked format such as "
                "`int-quantized`."
            )

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Clamped SwiGLU of GptOssExperts, over halves rather than even and odd"""
        gate, up = gate_up.chunk(2, dim=-1)
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        return (up + 1) * gate * torch.sigmoid(gate * self.alpha)


# register in registry
LinearExperts2D._registry[GptOssExperts] = GptOssLinearExperts
