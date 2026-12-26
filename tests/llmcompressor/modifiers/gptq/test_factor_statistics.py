import pytest
import torch
from compressed_tensors.compressors.pack_quantized import PackedQuantizationCompressor
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    fake_quantize,
    preset_name_to_scheme,
)
from compressed_tensors.quantization.lifecycle.initialize import (
    initialize_module_for_quantization,
)
from safetensors.torch import load_file, save_file

from llmcompressor.core import State
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.gptq.factor import FactorHessian, NystromSketch
from llmcompressor.modifiers.gptq.gptq_quantize import quantize_weight
from llmcompressor.modifiers.gptq.helpers import (
    _observer_qparam_bytes,
    quantization_peak_bytes,
)
from llmcompressor.modifiers.quantization.calibration import (
    initialize_observer,
    observe,
)


def test_streaming_statistics_match_empirical_projection(mocker):
    layer = torch.nn.Linear(37, 13)
    rng = torch.Generator().manual_seed(31)
    mod = GPTQModifier(hessian_rank=5, hessian_seed=7)
    inputs = [torch.randn(*shape, generator=rng) for shape in [(9, 37), (2, 3, 5, 37)]]
    masks = [torch.arange(x.numel() // 37) % 3 != 1 for x in inputs]
    mocker.patch(
        "llmcompressor.modifiers.gptq.base.get_current_loss_mask", side_effect=masks
    )
    for x in inputs:
        mod.calibrate_module(layer, (x,), None)
    sketch = mod._hessians[layer]
    assert isinstance(sketch, NystromSketch)
    x = torch.cat([v.reshape(-1, 37)[m] for v, m in zip(inputs, masks)]).double()
    n = len(x)
    assert mod._num_tokens[layer] == n == 26
    h = (2 / n) * (x.T @ x)
    omega = sketch.projection.double()
    y = h @ omega
    torch.testing.assert_close(sketch.product.double() / n, y, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(
        sketch.squares.double() / n, h.diag(), rtol=1e-6, atol=1e-6
    )
    stats = sketch.finish(mod._num_tokens[layer])
    nystrom = y @ torch.linalg.pinv(omega.T @ y, hermitian=True) @ y.T
    torch.testing.assert_close(
        stats.factor.double() @ stats.factor.double().T, nystrom, rtol=1e-4, atol=2e-5
    )
    torch.testing.assert_close(
        stats.full_diagonal().double(), h.diag(), rtol=2e-6, atol=2e-6
    )


def test_projection_uses_a_local_generator():
    state = torch.random.get_rng_state()
    first = NystromSketch.create(16, 4, 7, "cpu").projection
    repeat = NystromSketch.create(16, 4, 7, "cpu").projection
    other = NystromSketch.create(16, 4, 8, "cpu").projection
    assert torch.equal(torch.random.get_rng_state(), state)
    assert torch.equal(first, repeat)
    assert not torch.equal(first, other)


def test_sketch_only_when_calibration_state_is_smaller():
    mod = GPTQModifier(hessian_rank=4)
    for width in (9, 10):
        layer = torch.nn.Linear(width, 2)
        mod.calibrate_module(layer, (torch.ones(4, width),), None)
        assert isinstance(mod._hessians[layer], NystromSketch) == (width == 10)


def test_distributed_calibration_rejects_sketches(mocker):
    mocker.patch("llmcompressor.modifiers.gptq.base.is_distributed", return_value=True)
    with pytest.raises(ValueError, match="single-process"):
        GPTQModifier(hessian_rank=4).on_initialize(State())


def test_sketch_memory_matches_calibration_and_batch_cap():
    model = torch.nn.Sequential(torch.nn.Linear(1024, 128), torch.nn.Linear(128, 128))
    modifier = GPTQModifier(
        scheme="W4A16", hessian_rank=16, hessian_min_width=1024, batched_quantization=3
    )
    modifier.initialize(State(model=model))
    modifier.calibrate_module(model[0], (torch.ones(4, 1024),), None)
    modifier.calibrate_module(model[1], (torch.ones(4, 128),), None)
    assert modifier._hessians[model[1]].shape == (128, 128)
    sketch = modifier._hessians[model[0]]
    held, scratch = modifier.estimate_sequential_memory(model[0], 4)
    assert (
        held == sketch.projection.nbytes + sketch.product.nbytes + sketch.squares.nbytes
    )
    assert scratch == 3 * quantization_peak_bytes(model[0], 128, 16)
    assert modifier.estimate_sequential_memory(model[1], 4) == (
        128**2 * 4,
        3 * quantization_peak_bytes(model[1], 128),
    )


@pytest.mark.parametrize("preset", ["NVFP4", "W4A16"])
def test_batch_budget_counts_observer_output_dtypes(preset):
    layer = torch.nn.Linear(128, 4, bias=False, dtype=torch.bfloat16)
    layer.quantization_scheme = preset_name_to_scheme(preset, ["Linear"])
    initialize_module_for_quantization(layer)
    initialize_observer(layer, "weight")
    observe(layer, "weight")
    actual = layer.weight_observer.get_qparams()
    if preset == "NVFP4":
        assert layer.weight_scale.dtype == torch.bfloat16
        assert actual["scale"].dtype == actual["global_scale"].dtype == torch.float32
    assert _observer_qparam_bytes(layer) == sum(
        value.nbytes for value in actual.values() if value is not None
    )


def test_native_factor_hook_and_writeback_under_cpu_autocast():
    rng = torch.Generator().manual_seed(734)
    weight = torch.randn(12, 32, generator=rng).bfloat16()
    inputs = torch.randn(2, 12, 32, generator=rng).bfloat16()
    results = []
    for enabled in (False, True):
        layer = torch.nn.Linear(32, 12, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            layer.weight.copy_(weight)
        layer.quantization_scheme = QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(num_bits=4, strategy="group", group_size=8),
        )
        initialize_module_for_quantization(layer)
        initialize_observer(layer, "weight")
        layer.quantization_enabled = False
        mod = GPTQModifier(hessian_rank=5, block_size=8)
        mod._module_names[layer] = "proj"
        with (
            torch.no_grad(),
            torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled),
        ):
            with layer.register_forward_hook(mod.calibrate_module):
                layer(inputs)
            sketch = mod._hessians[layer]
            stat = sketch.finish(mod._num_tokens[layer])
            assert stat.factor.dtype == stat.diagonal.dtype == torch.float32
            mod.on_sequential_epoch_end(None, None, {"proj": layer})
        assert mod._num_compressed_modules == 1 and not mod._rtn_fallback_module_names
        results.append(
            (
                sketch.product,
                stat.factor,
                layer.weight,
                layer.weight_scale,
                layer.weight_zero_point,
            )
        )
    for plain, mixed in zip(*results):
        torch.testing.assert_close(plain, mixed, rtol=0, atol=0)


def test_all_masked_and_nonempty_layers_in_one_batch(mocker):
    mod = GPTQModifier(hessian_rank=4, batched_quantization=2, block_size=8)
    layers = [torch.nn.Linear(16, 2, bias=False) for _ in range(2)]
    x = torch.eye(16)
    mocker.patch(
        "llmcompressor.modifiers.gptq.base.get_current_loss_mask",
        side_effect=[torch.zeros(16), torch.ones(16)],
    )
    for i, layer in enumerate(layers):
        layer.quantization_scheme = QuantizationScheme(
            targets=["Linear"], weights=QuantizationArgs(num_bits=4, strategy="channel")
        )
        initialize_module_for_quantization(layer)
        initialize_observer(layer, "weight")
        observe(layer, "weight")
        mod._module_names[layer] = str(i)
        mod.calibrate_module(layer, (x,), None)
    original = layers[0].weight.detach().clone()
    mod.compress_modules()
    assert mod._rtn_fallback_module_names == ["0"]
    expected = fake_quantize(
        original, layers[0].weight_scale, None, layers[0].quantization_scheme.weights
    )
    torch.testing.assert_close(layers[0].weight, expected)
    assert not mod._hessians and not mod._num_tokens


def test_nonfinite_sketch_preserves_known_dead_columns_during_rtn():
    x = torch.tensor([[0.0, float("nan"), 1.0, 2.0]])
    sketch = NystromSketch.create(4, 3, 7, "cpu")
    sketch.update(x)
    stats = sketch.finish(1)
    hessians = [
        FactorHessian(stats.diagonal[None], stats.factor[None]),
        (2 * x.T @ x)[None],
    ]
    scale = torch.ones(1, 1, 1)
    args = QuantizationArgs(num_bits=4, strategy="channel")
    for hessian in hessians:
        q, _, fallback = quantize_weight(
            torch.ones(1, 1, 4),
            hessian,
            scale,
            torch.zeros_like(scale),
            None,
            args,
            blocksize=2,
        )
        assert fallback.tolist() == [True]
        assert q.flatten().tolist() == [0, 1, 1, 1]


@pytest.mark.parametrize("batch", [1, 2])
def test_fixed_factors_survive_native_pack_and_reload(tmp_path, batch):
    rng = torch.Generator().manual_seed(654)
    d = 1 + torch.rand(batch, 160, generator=rng)
    u = torch.randn(batch, 160, 5, generator=rng) * 0.15
    w = torch.randn(batch, 12, 160, generator=rng)
    # Exactly representable BF16 group scales make a one-code change observable.
    scale = (torch.randint(1, 9, (batch, 12, 5), generator=rng) / 16).bfloat16()
    zp = torch.zeros_like(scale, dtype=torch.int8)
    args = QuantizationArgs(
        num_bits=4, strategy="group", group_size=32, actorder="weight"
    )
    scheme = QuantizationScheme(targets=["Linear"], weights=args)
    dense = torch.diag_embed(d) + u @ u.mT
    packed = []
    for label, h in [("dense", dense), ("factor", FactorHessian(d, u))]:
        q, _, bad = quantize_weight(w.clone(), h, scale, zp, None, args, blocksize=64)
        assert not bad.any()
        for i in range(batch):
            state = {
                "weight": q[i].bfloat16(),
                "weight_scale": scale[i],
                "weight_zero_point": zp[i],
            }
            path = tmp_path / f"{label}{i}.safetensors"
            save_file(PackedQuantizationCompressor.compress(state, scheme), path)
            raw = load_file(path)
            actual = PackedQuantizationCompressor.decompress(raw, scheme)["weight"]
            torch.testing.assert_close(actual, state["weight"], rtol=0, atol=0)
            if label == "dense":
                packed.append(raw["weight_packed"])
            else:
                assert torch.equal(raw["weight_packed"], packed[i])
