"""SpinQuant keeps Gemma 2/3 outputs unchanged and refuses R1 for them."""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from llmcompressor import oneshot
from llmcompressor.core import State
from llmcompressor.modifiers.transform import SpinQuantModifier


def _tiny_model(model_type, path):
    torch.manual_seed(0)
    config = AutoConfig.for_model(
        model_type,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        head_dim=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    model = AutoModelForCausalLM.from_config(config).eval()
    with torch.no_grad():
        # trained norm weights are not uniform; random init leaves them uniform
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.add_(0.5 * torch.rand_like(param))
        # centering embeddings changes outputs on its own, so start centered
        embedding = model.get_input_embeddings().weight
        embedding.sub_(embedding.mean(-1, keepdim=True))
    # oneshot reads the config from model.name_or_path
    model.save_pretrained(path)
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()


@pytest.mark.parametrize("model_type", ["gemma2", "gemma3_text"])
def test_r2_preserves_gemma_outputs(model_type, tmp_path):
    model = _tiny_model(model_type, tmp_path)
    input_ids = torch.randint(
        3, 128, (2, 12), generator=torch.Generator().manual_seed(0)
    )
    with torch.no_grad():
        expected = model(input_ids=input_ids).logits

    modifier = SpinQuantModifier(rotations=["R2"], transform_type="hadamard")
    oneshot(model=model, recipe=modifier, pipeline="datafree")

    with torch.no_grad():
        logits = model(input_ids=input_ids.to(model.device)).logits.cpu()
    relative_change = (logits - expected).norm() / expected.norm()
    assert relative_change < 1e-5


def test_r1_raises_for_gemma(tmp_path):
    modifier = SpinQuantModifier(rotations=["R1", "R2"], transform_type="hadamard")
    with pytest.raises(ValueError, match="R1 is not supported"):
        modifier.on_initialize(State(model=_tiny_model("gemma2", tmp_path)))
