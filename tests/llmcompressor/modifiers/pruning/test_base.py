"""
Unit tests for the ``ExpertPruningModifierBase`` template shared by the REAP,
MoNe, HOPE, and RAZOR expert pruning modifiers.

The base owns the pruning lifecycle: argument validation, MoE layer
detection, hook attachment, per-layer finalization at
``SEQUENTIAL_EPOCH_END``, retained-expert selection, expert-sparsity config
recording, and report writing. The lifecycle is driven through
``_RecordingModifier``, a minimal concrete subclass whose saliency is the
per-expert routed-token count, so the template is exercised without any real
saliency metric. REAP-, MoNe-, HOPE-, and RAZOR-specific behavior is tested
in their own modules.
"""

import json

import pytest
import torch
from compressed_tensors.config import MoESparsityMethod
from compressed_tensors.offload import offload_module
from pydantic import PrivateAttr

from llmcompressor.core import Event, EventType
from llmcompressor.modeling.restructures.moe import context as moe_context
from llmcompressor.modifiers.factory import ModifierFactory
from llmcompressor.modifiers.pruning import (
    ExpertPruningModifierBase,
    HOPEPruningModifier,
    MoNePruningModifier,
    RazorPruningModifier,
    REAPPruningModifier,
)
from tests.llmcompressor.modifiers.pruning.fake_moe import (
    FakeMoEConfig,
    FakeMoEModel,
    make_state,
)


class _RecordingModifier(ExpertPruningModifierBase):
    """Minimal concrete subclass recording calls into the template hooks.

    Its saliency metric is the per-expert number of routed tokens, so
    retained-expert selections and reports can be checked against the
    recorded counts."""

    sparsity_method = MoESparsityMethod.PRUNE

    _expert_hook_calls: list = PrivateAttr(default_factory=list)
    _block_hook_calls: list = PrivateAttr(default_factory=list)
    _reduced_layers: list = PrivateAttr(default_factory=list)

    def init_moe_stats(
        self,
        layer_name: str,
        num_experts: int,
        hidden_dim: int,
        device: torch.device,
    ):
        self._moe_stats[layer_name] = {
            "count": torch.zeros(num_experts, dtype=torch.float32, device=device),
        }

    def expert_hook(
        self,
        layer_name: str,
        expert_idx: int,
        module: torch.nn.Module,
        args: tuple,
        output: torch.Tensor,
    ):
        if layer_name in self._moe_stats:
            self._expert_hook_calls.append((layer_name, expert_idx))

    def experts_block_hook(
        self,
        layer_name: str,
        moe: torch.nn.Module,
        module: torch.nn.Module,
        args: tuple,
        output: torch.Tensor,
    ):
        if layer_name not in self._moe_stats:
            return
        self._block_hook_calls.append(layer_name)
        topk_indices = args[1]
        self._moe_stats[layer_name]["count"].index_add_(
            0,
            topk_indices.reshape(-1).to(torch.long),
            torch.ones(topk_indices.numel(), dtype=torch.float32),
        )

    def reduce_moe_stats(self, layer_name: str):
        self._reduced_layers.append(layer_name)

    def saliency(self, layer_name: str) -> torch.Tensor:
        return self._moe_stats[layer_name]["count"]


def _model(num_experts=8, num_hidden_layers=2, **config_kwargs) -> FakeMoEModel:
    config = FakeMoEConfig(
        num_experts=num_experts,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        **config_kwargs,
    )
    model = FakeMoEModel(config)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Tests: registration and argument validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.usefixtures("setup_modifier_factory")
@pytest.mark.parametrize(
    "modifier_cls",
    [
        REAPPruningModifier,
        MoNePruningModifier,
        HOPEPruningModifier,
        RazorPruningModifier,
    ],
)
def test_expert_pruning_modifiers_are_registered(modifier_cls):
    """All expert pruning modifiers resolve from their recipe names."""
    modifier = ModifierFactory.create(
        type_=modifier_cls.__name__,
        allow_experimental=False,
        allow_registered=True,
        sparsity=0.5,
    )
    assert isinstance(modifier, modifier_cls)


@pytest.mark.unit
@pytest.mark.parametrize(
    "modifier_cls",
    [
        REAPPruningModifier,
        MoNePruningModifier,
        HOPEPruningModifier,
        RazorPruningModifier,
    ],
)
def test_validates_arguments(modifier_cls):
    # sparsity must be in [0, 1)
    with pytest.raises(ValueError, match="sparsity"):
        modifier_cls(sparsity=1.0)
    with pytest.raises(ValueError, match="sparsity"):
        modifier_cls(sparsity=-0.1)

    # report_path must be a .json file
    with pytest.raises(ValueError, match=r"\.json"):
        modifier_cls(sparsity=0.5, report_path="report.pkl")

    # report-only mode (sparsity == 0) requires a report_path, since the
    # report is then the modifier's only output
    with pytest.raises(ValueError, match="report_path"):
        modifier_cls(sparsity=0.0)

    modifier_cls(sparsity=0.0, report_path="report.json")


# ---------------------------------------------------------------------------
# Tests: initialization
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "modifier_cls",
    [
        REAPPruningModifier,
        MoNePruningModifier,
        HOPEPruningModifier,
        RazorPruningModifier,
    ],
)
def test_initialize_rejects_sparsity_that_prunes_no_experts(modifier_cls):
    """A sparsity which rounds to zero experts pruned is a no-op, so it fails
    fast rather than silently doing nothing."""
    modifier = modifier_cls(sparsity=0.001)
    with pytest.raises(ValueError, match="0 experts to prune"):
        modifier.initialize(make_state(_model(num_experts=100)))


@pytest.mark.unit
@pytest.mark.parametrize("modifier_cls", [REAPPruningModifier, RazorPruningModifier])
def test_initialize_rejects_overly_aggressive_sparsity(modifier_cls):
    """Pruning below the router's top_k would leave it unable to route."""
    config = FakeMoEConfig(num_experts=8)
    config.num_experts_per_tok = 5
    model = FakeMoEModel(config)

    modifier = modifier_cls(sparsity=0.75)  # would leave only 2 of 8 experts
    with pytest.raises(ValueError, match="too aggressive"):
        modifier.initialize(make_state(model))


@pytest.mark.unit
def test_mone_initialize_accepts_aggressive_sparsity():
    """MoNe collapses dropped experts into constant novices which stay
    routable (the router keeps its full width), so no sparsity is too
    aggressive for it."""
    config = FakeMoEConfig(num_experts=8)
    config.num_experts_per_tok = 5
    model = FakeMoEModel(config)

    modifier = MoNePruningModifier(sparsity=0.75)  # would leave only 2 of 8 experts
    modifier.initialize(make_state(model))
    assert modifier.initialized
    assert modifier._n_experts_to_drop == 6


@pytest.mark.unit
@pytest.mark.parametrize(
    "modifier_cls",
    [
        REAPPruningModifier,
        MoNePruningModifier,
        HOPEPruningModifier,
        RazorPruningModifier,
    ],
)
@pytest.mark.parametrize("weight_device", ["cpu", "meta"])
def test_pruning_statistics_use_real_execution_device(
    modifier_cls, weight_device, monkeypatch
):
    model = _model().to(weight_device)
    if weight_device == "cpu":
        for module in model.modules():
            offload_module(module, onload_device="cpu", offload_device="cpu")
    modifier = modifier_cls(sparsity=0.5)
    state = make_state(model)
    modifier.initialize(state)

    def meta_execution_device():
        assert weight_device == "meta", "Real models must keep their execution device"
        return torch.device("cpu")

    monkeypatch.setattr(
        "llmcompressor.modifiers.pruning.expert_sparsity.base.get_main_device",
        meta_execution_device,
    )

    modifier.update_event(state, Event(type_=EventType.CALIBRATION_START))

    assert set(modifier._moe_stats) == {"layers.0", "layers.1"}
    for stats in modifier._moe_stats.values():
        for value in stats.values():
            assert value.device == torch.device("cpu")
            assert value.count_nonzero().item() == 0
    assert all(
        parameter.device.type == weight_device for parameter in model.parameters()
    )


# ---------------------------------------------------------------------------
# Tests: retained-expert selection
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_compute_retained_experts_drops_lowest_saliency():
    """The lowest-saliency experts are dropped globally, with the retained
    experts returned in ascending index order."""
    modifier = REAPPruningModifier(sparsity=0.375)  # 3 of 8
    modifier.initialize(make_state(FakeMoEModel(FakeMoEConfig(num_experts=8))))
    modifier.init_moe_stats("layer", 8, 4, torch.device("cpu"))
    stats = modifier._moe_stats["layer"]
    stats["sum_saliency"] = torch.tensor(
        [0.1, 0.5, 0.8, 0.3, 0.7, 0.2, 0.9, 0.4], dtype=torch.float32
    )
    stats["count"] = torch.ones(8, dtype=torch.int)

    retained, saliency = modifier.compute_retained_experts(
        "layer", stats["count"].device
    )

    # the 3 lowest-saliency experts (0, 5, 3) are dropped
    assert retained == [1, 2, 4, 6, 7]
    assert saliency.tolist() == pytest.approx([0.1, 0.5, 0.8, 0.3, 0.7, 0.2, 0.9, 0.4])


@pytest.mark.unit
def test_compute_retained_experts_is_balanced_per_group():
    """Group-limited routers must keep every group routable, so the drop is
    split equally across groups."""
    modifier = REAPPruningModifier(sparsity=0.25)  # 2 of 8, 1 per group
    modifier.initialize(
        make_state(FakeMoEModel(FakeMoEConfig(num_experts=8, n_group=2, topk_group=1)))
    )
    modifier.init_moe_stats("layer", 8, 4, torch.device("cpu"))
    stats = modifier._moe_stats["layer"]
    stats["sum_saliency"] = torch.tensor(
        [0.1, 0.9, 0.8, 0.7, 0.6, 0.2, 0.5, 0.4], dtype=torch.float32
    )
    stats["count"] = torch.ones(8, dtype=torch.int)

    retained, _ = modifier.compute_retained_experts("layer", stats["count"].device)

    # group [0, 4): drop expert 0; group [4, 8): drop expert 5
    assert retained == [1, 2, 3, 4, 6, 7]


# ---------------------------------------------------------------------------
# Tests: lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_lifecycle_prunes_each_calibrated_layer(tmp_path):
    """The base detects the MoE layers, attaches the subclass's hooks, hands
    each completed layer's statistics to the subclass's saliency, prunes its
    lowest-saliency experts at ``SEQUENTIAL_EPOCH_END``, records the
    expert-sparsity config, and writes the subclass's statistics to
    ``report_path`` in MoE-layer order."""
    torch.manual_seed(42)
    model = _model(num_experts=8, num_hidden_layers=2)
    report_path = str(tmp_path / "report.json")
    modifier = _RecordingModifier(sparsity=0.5, report_path=report_path)
    state = make_state(model)

    modifier.initialize(state)
    assert modifier._n_experts_to_drop == 4

    # calibration start: both MoE layers are detected and initialized with
    # statistics
    modifier.update_event(state, Event(type_=EventType.CALIBRATION_START))
    assert sorted(modifier._moe_stats) == ["layers.0", "layers.1"]

    # an epoch end before any data: every layer is still reduced (so
    # distributed ranks stay aligned) but stays pending and unpruned
    modifier.update_event(state, Event(type_=EventType.SEQUENTIAL_EPOCH_END))
    assert sorted(modifier._reduced_layers) == ["layers.0", "layers.1"]
    assert len(modifier._moe_stats) == 2
    assert modifier._retained_experts == {}

    # calibration data flows through the subclass's hooks
    with torch.no_grad():
        model(torch.randn(2, 8, 16))
    assert modifier._block_hook_calls == ["layers.0", "layers.1"]
    assert len(modifier._expert_hook_calls) > 0
    assert all(stats["count"].sum() > 0 for stats in modifier._moe_stats.values())

    # epoch end: every layer saw tokens, so each is pruned to its retained
    # experts and its statistics are freed
    modifier.update_event(state, Event(type_=EventType.SEQUENTIAL_EPOCH_END))
    assert len(modifier._moe_stats) == 0
    for moe_name, retained in modifier._retained_experts.items():
        assert len(retained) == 4
        layer = model.get_submodule(moe_name)
        assert layer.experts.num_experts == 4
        assert layer.gate.weight.shape[0] == 4

    # calibration end: the hooks are removed
    modifier.update_event(state, Event(type_=EventType.CALIBRATION_END))
    assert len(modifier._hooks) == 0

    modifier.finalize(state)

    # the expert-sparsity config records the per-layer retained counts with
    # the subclass's sparsity method
    assert model._moe_sparsity_config.method == MoESparsityMethod.PRUNE
    assert model._moe_sparsity_config.num_experts == [4, 4]

    # the report holds the subclass's statistics, ordered by layer
    with open(report_path) as f:
        report = json.load(f)
    assert sorted(report) == ["count", "saliency"]
    for values in report.values():
        assert len(values) == 2
        assert len(values[0]) == 8


@pytest.mark.unit
def test_report_only_mode_skips_pruning(tmp_path):
    """With ``sparsity=0.0`` statistics are still collected and reported, but
    no experts are pruned and no sparsity config is recorded."""
    torch.manual_seed(42)
    model = _model(num_experts=8, num_hidden_layers=2)
    report_path = str(tmp_path / "report.json")
    modifier = _RecordingModifier(sparsity=0.0, report_path=report_path)
    state = make_state(model)

    modifier.initialize(state)
    modifier.update_event(state, Event(type_=EventType.CALIBRATION_START))
    with torch.no_grad():
        model(torch.randn(2, 8, 16))
    modifier.update_event(state, Event(type_=EventType.SEQUENTIAL_EPOCH_END))
    modifier.update_event(state, Event(type_=EventType.CALIBRATION_END))
    modifier.finalize(state)

    # no layer was pruned or marked as pruned
    assert all(retained is None for retained in modifier._retained_experts.values())
    assert not hasattr(model, "_moe_sparsity_config")
    for layer in model.layers:
        assert layer.experts.num_experts == 8
        assert layer.gate.weight.shape[0] == 8

    with open(report_path) as f:
        report = json.load(f)
    assert len(report["saliency"]) == 2


@pytest.mark.unit
def test_ignored_layers_collect_stats_but_are_not_pruned():
    """Layers matching an ``ignore`` pattern are still tracked (their
    statistics join the report and the distributed collectives) but never
    pruned; the expert-sparsity config marks them with ``None``."""
    torch.manual_seed(42)
    model = _model(num_experts=8, num_hidden_layers=3)
    modifier = _RecordingModifier(sparsity=0.5, ignore=["layers.1"])
    state = make_state(model)

    modifier.initialize(state)
    modifier.update_event(state, Event(type_=EventType.CALIBRATION_START))
    assert len(modifier._moe_stats) == 3

    with torch.no_grad():
        model(torch.randn(2, 8, 16))
    modifier.update_event(state, Event(type_=EventType.SEQUENTIAL_EPOCH_END))
    modifier.update_event(state, Event(type_=EventType.CALIBRATION_END))
    modifier.finalize(state)

    assert model.layers[0].experts.num_experts == 4
    assert model.layers[1].experts.num_experts == 8  # ignored
    assert model.layers[1].gate.weight.shape[0] == 8
    assert model.layers[2].experts.num_experts == 4

    # ignored layers are marked as unpruned in the per-layer config
    assert model._moe_sparsity_config.num_experts == [4, None, 4]


@pytest.mark.unit
@pytest.mark.parametrize("ignore_mtp", [False, True])
def test_ignored_layers_which_never_run_are_not_tracked(ignore_mtp):
    """MoE layers which calibration never executes (ex. MTP layers) are recorded
    as unpruned, which collides with the decoder layer of the same index unless
    they are ignored"""
    import copy

    torch.manual_seed(42)
    model = _model(num_experts=8, num_hidden_layers=2)
    # an MTP layer holds its own MoE named `layers.0`, which forward never runs
    model.mtp = torch.nn.Module()
    model.mtp.layers = torch.nn.ModuleList([copy.deepcopy(model.layers[0])])
    ignore = ["re:^mtp\\..*"] if ignore_mtp else []
    modifier = _RecordingModifier(sparsity=0.5, ignore=ignore)
    state = make_state(model)

    modifier.initialize(state)
    modifier.update_event(state, Event(type_=EventType.CALIBRATION_START))
    with torch.no_grad():
        model(torch.randn(2, 8, 16))
    modifier.update_event(state, Event(type_=EventType.SEQUENTIAL_EPOCH_END))
    modifier.update_event(state, Event(type_=EventType.CALIBRATION_END))

    if not ignore_mtp:
        with pytest.raises(ValueError, match="both map to decoder layer 0"):
            modifier.finalize(state)
        return

    modifier.finalize(state)
    assert model._moe_sparsity_config.num_experts == [4, 4]
    assert model.mtp.layers[0].experts.num_experts == 8


# ---------------------------------------------------------------------------
# Tests: sequential memory estimates
# ---------------------------------------------------------------------------

# (held, scratch) for one MoE layer of FakeMoEConfig(8 experts, 16 hidden,
# top-2 routing) with 8 calibration tokens under sparse execution: held is the
# layer's accumulated statistics, scratch the per-batch expert buffers
_EXPECTED_ESTIMATES = {
    _RecordingModifier: (32, 0),
    REAPPruningModifier: (64, 192),
    HOPEPruningModifier: (544, 576),
    MoNePruningModifier: (1092, 1152),
    RazorPruningModifier: (64, 3072),
}


@pytest.mark.unit
@pytest.mark.parametrize(
    "modifier_cls",
    list(_EXPECTED_ESTIMATES),
    ids=lambda cls: cls.__name__,
)
def test_estimate_sequential_memory(modifier_cls):
    """The estimate charges a MoE layer the statistics it accumulates until it
    is pruned (held) and the per-batch expert buffers recorded while
    calibrating it (scratch)."""
    model = _model()
    state = make_state(model)
    modifier = modifier_cls(sparsity=0.5)
    modifier.initialize(state)
    modifier.update_event(state, Event(type_=EventType.CALIBRATION_START))

    moe = model.layers[0]
    assert (
        modifier.estimate_sequential_memory(moe, num_tokens=8)
        == (_EXPECTED_ESTIMATES[modifier_cls])
    )

    # modules which are not MoE layers hold and scratch nothing
    assert modifier.estimate_sequential_memory(model, num_tokens=8) == (0, 0)
    assert modifier.estimate_sequential_memory(torch.nn.Linear(4, 4), num_tokens=8) == (
        0,
        0,
    )

    # layers whose statistics were freed at their epoch end hold nothing
    with torch.no_grad():
        model(torch.randn(2, 8, 16))
    modifier.update_event(state, Event(type_=EventType.SEQUENTIAL_EPOCH_END))
    assert modifier.estimate_sequential_memory(moe, num_tokens=8) == (0, 0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("modifier_cls", "expected"),
    [
        (REAPPruningModifier, (64, 768)),
        (MoNePruningModifier, (1092, 4608)),
    ],
    ids=lambda value: value.__name__ if isinstance(value, type) else None,
)
def test_estimate_sequential_memory_calibrate_all(modifier_cls, expected, monkeypatch):
    """Under the calibrate-all-experts flag every expert runs on every token,
    so the per-batch buffers recorded for a layer grow accordingly."""
    monkeypatch.setattr(moe_context, "_CALIBRATE_ALL_EXPERTS", True)

    model = _model()
    state = make_state(model)
    modifier = modifier_cls(sparsity=0.5)
    modifier.initialize(state)
    modifier.update_event(state, Event(type_=EventType.CALIBRATION_START))

    assert (
        modifier.estimate_sequential_memory(model.layers[0], num_tokens=8) == expected
    )
