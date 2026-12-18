import math
from unittest.mock import patch

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch.utils.data import DataLoader
from transformers import MixtralConfig, MixtralForCausalLM, PreTrainedTokenizerFast

from llmcompressor import oneshot
from llmcompressor.modeling.restructures.moe.context import (
    _expert_forward,
    _expert_forward_context,
)
from llmcompressor.modifiers.gptq import GPTQModifier, helpers

pytestmark = pytest.mark.skipif(
    torch.accelerator.current_accelerator(check_available=True) != torch.device("cuda"),
    reason="requires CUDA",
)


@torch.no_grad()
def test_scoped_gram_matches_independent_updates():
    layers = [torch.nn.Linear(128, 64, device="cuda") for _ in range(2)]
    # Transposed layout also exercises the same operand strides on both paths.
    shared = torch.randn(128, 32, device="cuda", dtype=torch.bfloat16).t()
    mask = torch.arange(32, device="cuda") % 2 == 0
    hessians = [torch.randn(128, 128, device="cuda") for _ in layers]
    counts = [torch.tensor(5.0, device="cuda") for _ in layers]
    expected = [h.clone() for h in hessians]
    expected_counts = [n.clone() for n in counts]

    with patch.object(helpers, "_gram", wraps=helpers._gram) as gram:

        def check(i, inp, *, hit=False, mask=None):
            calls = gram.call_count
            helpers.accumulate_hessian(inp, layers[i], hessians[i], counts[i], mask)
            assert gram.call_count - calls == int(not hit)
            x = (inp if mask is None else inp[mask]).t()
            x = math.sqrt(2) * x.float()
            expected[i] += x.matmul(x.t())
            expected_counts[i] += x.shape[-1]
            assert torch.equal(
                hessians[i].view(torch.uint8), expected[i].view(torch.uint8)
            )
            assert torch.equal(counts[i], expected_counts[i])

        with _expert_forward_context(shared):
            check(0, shared)
            check(1, shared, hit=True)
            check(0, shared.clone())
            check(0, shared, mask=mask)
            check(1, shared, mask=torch.zeros_like(mask))
            current = torch.accelerator.current_stream(shared.device)
            other = torch.Stream(device=shared.device)
            other.wait_stream(current)
            with other:
                check(1, shared)
            current.wait_stream(other)
            shared.add_(1)
            check(1, shared)
            check(0, shared)

        check(1, shared)
        with pytest.raises(RuntimeError, match="stop"):
            with _expert_forward_context(shared):
                check(1, shared)
                check(0, shared, hit=True)
                raise RuntimeError("stop")
        assert _expert_forward.get() is None


@pytest.mark.parametrize("masked, expected_grams", [(False, 1), (True, 4)])
def test_oneshot_uses_shared_expert_gram(tmp_path, masked, expected_grams):
    # Offline TinyMoE. Let ordinary oneshot linearize the fused HF experts.
    config = MixtralConfig(
        vocab_size=128,
        dtype=torch.bfloat16,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=2,
        num_experts_per_tok=1,
        use_cache=False,
        attn_implementation="eager",
    )
    config.save_pretrained(tmp_path)
    config.name_or_path = str(tmp_path)
    model = MixtralForCausalLM(config).to(torch.bfloat16)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<pad>": 0}, unk_token="<pad>")),
        pad_token="<pad>",
    )
    row = torch.arange(16)
    sample = {"input_ids": row, "attention_mask": torch.ones_like(row)}
    if masked:
        sample["loss_mask"] = row % 2 == 0
    data = DataLoader([sample])
    with patch.object(helpers, "_gram", wraps=helpers._gram) as gram:
        oneshot(
            model=model,
            tokenizer=tokenizer,
            dataset=data,
            recipe=GPTQModifier(targets=["re:.*(gate_proj|up_proj)$"], scheme="W4A16"),
            pipeline="sequential",
            num_calibration_samples=1,
            max_seq_length=16,
            moe_calibrate_all_experts=True,
            use_loss_mask=masked,
        )
    # Two gate/up pairs. Only the unmasked run can skip three matmuls.
    assert gram.call_count == expected_grams
    targets = [
        m for n, m in model.named_modules() if n.endswith(("gate_proj", "up_proj"))
    ]
    assert len(targets) == 4 and all(hasattr(m, "weight_scale") for m in targets)
    assert _expert_forward.get() is None
