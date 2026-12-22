import warnings

import pytest
import torch
import yaml

# Suppress deprecation warning for AWQModifier import as this test
# explicitly tests backward compatibility of the deprecated API
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from llmcompressor.modifiers.awq import AWQModifier

from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.qad import QADModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform import AWQModifier as AWQTransformModifier
from llmcompressor.modifiers.transform import SmoothQuantModifier
from llmcompressor.modifiers.transform.smoothquant.base import SmoothQuantMapping
from llmcompressor.recipe import Recipe
from llmcompressor.recipe.utils import append_recipe_dict
from llmcompressor.sentinel import Sentinel
from tests.llmcompressor.helpers import valid_recipe_strings


@pytest.mark.parametrize("recipe_str", valid_recipe_strings())
def test_recipe_create_instance_accepts_valid_recipe_string(recipe_str):
    recipe = Recipe.create_instance(recipe_str)
    assert recipe is not None, "Recipe could not be created from string"


@pytest.mark.parametrize("recipe_str", valid_recipe_strings())
def test_recipe_create_instance_accepts_valid_recipe_file(recipe_str, tmp_path):
    content = yaml.safe_load(recipe_str)
    # Written through tmp_path rather than `NamedTemporaryFile`: on Windows the open
    # handle denies the reopen that `Recipe.create_instance` does, so the test raised
    # PermissionError there. Dumping to a closed path is also what a user does.
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(content), encoding="utf-8")
    recipe = Recipe.create_instance(str(recipe_path))
    assert recipe is not None, "Recipe could not be created from file"


@pytest.mark.parametrize("recipe_str", valid_recipe_strings())
def test_serialization(recipe_str):
    recipe_instance = Recipe.create_instance(recipe_str)
    serialized_recipe = recipe_instance.yaml()
    recipe_from_serialized = Recipe.create_instance(serialized_recipe)

    expected_dict = recipe_instance.to_dict()
    actual_dict = recipe_from_serialized.to_dict()

    assert expected_dict == actual_dict


def test_serialization_of_default_quantization_type():
    # `type` is left out, so compressed-tensors keeps the QuantizationType default
    modifier = QuantizationModifier(
        config_groups={
            "group_0": {
                "targets": ["Linear"],
                "weights": {"num_bits": 8, "symmetric": True, "strategy": "channel"},
            }
        },
        kv_cache_scheme={"num_bits": 8, "symmetric": True, "strategy": "tensor"},
    )
    serialized_recipe = Recipe.from_modifiers(modifier).yaml()
    assert "!!python" not in serialized_recipe

    reloaded = Recipe.create_instance(serialized_recipe).modifiers[0]
    assert reloaded.config_groups["group_0"].weights.type == "int"
    assert reloaded.kv_cache_scheme.type == "int"


def test_serialization_keeps_explicit_gptq_actorder_none():
    # https://github.com/vllm-project/llm-compressor/issues/3369 point 1:
    # an explicitly set actorder=None must survive a recipe.yaml round trip
    # instead of falling back to the "static" default
    modifier = GPTQModifier(
        targets="Linear", scheme="W4A16", ignore=["lm_head"], actorder=None
    )
    serialized_recipe = Recipe.from_modifiers(modifier).yaml()
    assert "actorder: null" in serialized_recipe

    reloaded = Recipe.create_instance(serialized_recipe).modifiers[0]
    assert reloaded.actorder is None
    assert (
        reloaded.resolve_quantization_config().config_groups["group_0"].weights.actorder
        is None
    )


def test_serialization_keeps_config_groups_actorder_weight():
    # https://github.com/vllm-project/llm-compressor/issues/3369 point 2:
    # the Sentinel("static") default must not be written out as the plain
    # string "static", or a config_groups actorder="weight" no longer
    # resolves after reload
    weights = {
        "num_bits": 4,
        "type": "int",
        "symmetric": True,
        "strategy": "group",
        "group_size": 128,
        "actorder": "weight",
    }
    modifier = GPTQModifier(
        ignore=["lm_head"],
        config_groups={"group_0": {"targets": ["Linear"], "weights": weights}},
    )
    expected = (
        modifier.resolve_quantization_config().config_groups["group_0"].weights.actorder
    )
    serialized_recipe = Recipe.from_modifiers(modifier).yaml()
    assert "actorder: static" not in serialized_recipe

    reloaded = Recipe.create_instance(serialized_recipe).modifiers[0]
    assert isinstance(reloaded.actorder, Sentinel)
    assert (
        reloaded.resolve_quantization_config().config_groups["group_0"].weights.actorder
        == expected
    )


@pytest.mark.parametrize(
    "offload_device", [None, torch.device("cpu")], ids=["default", "cpu"]
)
def test_serialization_of_awq_offload_device(offload_device):
    awq = AWQTransformModifier()
    if offload_device is not None:
        # set by AWQModifier.on_initialize for MoE models
        awq.offload_device = offload_device
    modifiers = [awq, QuantizationModifier(targets="Linear", scheme="W4A16")]
    serialized_recipe = Recipe.from_modifiers(modifiers).yaml()
    assert "!!python" not in serialized_recipe

    reloaded = Recipe.create_instance(serialized_recipe).modifiers[0]
    if offload_device is None:
        # the default is resolved again when the modifier is initialized
        assert isinstance(reloaded.offload_device, Sentinel)
    else:
        assert torch.device(reloaded.offload_device) == offload_device


def test_serialization_of_qad_offload_device():
    modifier = QADModifier(offload_device=torch.device("cpu"))
    serialized_recipe = Recipe.from_modifiers(modifier).yaml()
    assert "!!python" not in serialized_recipe

    reloaded = Recipe.create_instance(serialized_recipe).modifiers[0]
    assert reloaded.offload_device == "cpu"
    # saving the reloaded recipe gives the same file
    assert Recipe.from_modifiers(reloaded).yaml() == serialized_recipe


def test_serialization_skips_resolved_mappings():
    # resolved_mappings_ holds modules until the modifier is finalized
    modifier = SmoothQuantModifier()
    layer = torch.nn.Linear(2, 2)
    modifier.resolved_mappings_ = [SmoothQuantMapping("layer", layer, [layer])]
    serialized_recipe = Recipe.from_modifiers(modifier).yaml()
    assert "resolved_mappings_" not in serialized_recipe

    Recipe.create_instance(serialized_recipe)


def test_serialization_skips_callables():
    modifier = SmoothQuantModifier(calibration_function=lambda module: module)
    serialized_recipe = Recipe.from_modifiers(modifier).yaml()
    assert "!!python" not in serialized_recipe

    reloaded = Recipe.create_instance(serialized_recipe).modifiers[0]
    assert reloaded.calibration_function is None


def test_recipe_yaml_appends_to_saved_recipe(tmp_path):
    modifier = QuantizationModifier(
        config_groups={"group_0": {"targets": ["Linear"], "weights": {"num_bits": 8}}}
    )
    recipe_path = tmp_path / "recipe.yaml"
    Recipe.from_modifiers(modifier).yaml(file_path=recipe_path)

    # what a later oneshot does when the model directory has a recipe.yaml
    next_recipe = Recipe.from_modifiers(
        QuantizationModifier(targets="lm_head", scheme="FP8_DYNAMIC")
    )
    merged = next_recipe.yaml(existing_recipe_path=recipe_path)

    reloaded = Recipe.create_instance(merged)
    assert len(reloaded.modifiers) == 2


def test_recipe_creates_correct_modifier():
    start = 1
    end = 10
    targets = "Linear"

    yaml_str = f"""
        test_stage:
            quantization_modifiers:
                GPTQModifier:
                    start: {start}
                    end: {end}
                    targets: {targets}
        """

    recipe_instance = Recipe.create_instance(yaml_str)

    stage_modifiers = recipe_instance.modifiers
    assert len(modifiers := stage_modifiers) == 1
    from llmcompressor.modifiers.gptq import GPTQModifier

    assert isinstance(modifier := modifiers[0], GPTQModifier)
    assert modifier.start == start
    assert modifier.end == end


@pytest.mark.parametrize("stage_name", ["default", "custom", "custom_stage"])
def test_recipe_from_dict_loads_numbered_stages(stage_name):
    first = Recipe.from_modifiers(
        QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC"),
        modifier_group_name=stage_name,
    )
    second = Recipe.from_modifiers(
        QuantizationModifier(targets="Linear", scheme="W8A8"),
        modifier_group_name=stage_name,
    )
    merged = append_recipe_dict(first.to_dict(), second.to_dict())
    assert list(merged) == [f"{stage_name}_stage_0", f"{stage_name}_stage_1"]

    recipe = Recipe.from_dict(merged)

    assert [m.scheme for m in recipe.modifiers] == ["FP8_DYNAMIC", "W8A8"]
    assert recipe.stage == stage_name


def test_recipe_can_be_created_from_modifier_instances():
    modifier = QuantizationModifier(
        scheme="FP8",
        group="quantization",
    )
    group_name = "dummy"

    # for pep8 compliance
    recipe_str = (
        f"{group_name}_stage:\n"
        "   quantization_modifiers:\n"
        "       QuantizationModifier:\n"
        "           scheme: FP8\n"
    )

    expected_recipe_instance = Recipe.create_instance(recipe_str)
    expected_modifiers = expected_recipe_instance.modifiers

    actual_recipe_instance = Recipe.create_instance(
        [modifier], modifier_group_name=group_name
    )
    actual_modifiers = actual_recipe_instance.modifiers

    # assert num stages is the same
    assert len(actual_modifiers) == len(expected_modifiers)

    # assert num modifiers in each stage is the same
    assert len(actual_modifiers) == len(expected_modifiers)

    # assert modifiers in each stage are the same type
    # and have the same parameters
    for actual_modifier, expected_modifier in zip(actual_modifiers, expected_modifiers):
        assert isinstance(actual_modifier, type(expected_modifier))
        assert actual_modifier.model_dump() == expected_modifier.model_dump()


@pytest.mark.parametrize(
    "modifiers,is_valid",
    [
        (
            [
                AWQModifier(
                    ignore=["lm_head"],
                    scheme="W4A16_ASYM",
                    targets=["Linear"],
                    duo_scaling="both",
                )
            ],
            True,
        ),
        (
            AWQModifier(
                ignore=["lm_head"],
                scheme="W4A16_ASYM",
                targets=["Linear"],
                duo_scaling="both",
            ),
            True,
        ),
        (
            [
                AWQTransformModifier(
                    duo_scaling="both",
                )
            ],
            False,
        ),
        (
            AWQTransformModifier(
                duo_scaling="both",
            ),
            False,
        ),
        (
            [
                AWQTransformModifier(
                    duo_scaling="both",
                ),
                QuantizationModifier(
                    ignore=["lm_head"],
                    scheme="W4A16_ASYM",
                    targets=["Linear"],
                ),
            ],
            True,
        ),
        (
            [
                QuantizationModifier(
                    ignore=["lm_head"],
                    scheme="W4A16_ASYM",
                    targets=["Linear"],
                ),
                AWQTransformModifier(
                    duo_scaling="both",
                ),
            ],
            False,
        ),
        (
            [
                AWQTransformModifier(
                    duo_scaling="both",
                ),
                GPTQModifier(
                    ignore=["lm_head"],
                    scheme="W4A16_ASYM",
                    targets=["Linear"],
                ),
            ],
            True,
        ),
    ],
)
def test_recipe_validate_after(modifiers, is_valid):
    if is_valid:
        Recipe.create_instance(modifiers)
    else:
        with pytest.raises(ValueError):
            Recipe.create_instance(modifiers)


def test_lifecycle_initialize_returns_a_list_when_already_initialized():
    """A repeat `initialize()` must return a list and must not touch the state.

    `CompressionLifecycle.initialize` is annotated `-> list[Any]`; the early return used
    to be bare, so a second call handed `None` to `ModifiedState.modifier_data`, and it
    ran after `state.update()` so the kwargs landed in a state no modifier had seen.
    """
    from llmcompressor.core import create_session

    with create_session() as session:
        session.initialize()
        model_before = session.state.model
        second = session.initialize(model=object())
        assert isinstance(second.modifier_data, list)
        assert session.state.model is model_before


def test_recipe_yaml_returns_string_when_file_path_given(tmp_path):
    """`yaml(file_path=...)` must still return the serialised string.

    `yaml.dump(stream=...)` returns None, so passing the stream and returning its
    result hands back None whenever a file is also written.
    """
    recipe = Recipe(modifiers=[], stage="quantized")
    recipe_path = tmp_path / "recipe.yaml"

    returned = recipe.yaml(file_path=recipe_path)

    assert returned is not None
    assert returned == recipe_path.read_text(encoding="utf-8")
