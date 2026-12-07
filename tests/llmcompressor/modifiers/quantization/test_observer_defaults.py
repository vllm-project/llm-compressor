from compressed_tensors.quantization import preset_name_to_scheme

from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.quantization.helpers import (
    get_default_weight_observer,
)
from llmcompressor.modifiers.quantization.quantization import QuantizationMixin
from llmcompressor.observers import Observer


def test_observer_defaults_are_based_on_scheme_location():
    modifier = QuantizationModifier(
        config_groups={
            "group_0": {
                "targets": ["Linear"],
                "weights": {},
                "input_activations": {},
                "output_activations": {},
            }
        }
    )

    scheme = modifier.resolve_quantization_config().config_groups["group_0"]
    assert scheme.weights.observer == "memoryless_minmax"
    assert scheme.input_activations.observer == "minmax"
    assert scheme.output_activations.observer == "minmax"


def test_scheme_observer_is_preserved():
    modifier = QuantizationModifier(
        config_groups={
            "group_0": {
                "targets": ["Linear"],
                "weights": {"observer": "memoryless_mse"},
                "input_activations": {"observer": "static_minmax"},
            }
        }
    )

    scheme = modifier.resolve_quantization_config().config_groups["group_0"]
    assert scheme.weights.observer == "memoryless_mse"
    assert scheme.input_activations.observer == "static_minmax"


def test_modifier_observer_overrides_scheme():
    modifier = QuantizationModifier(
        input_observer="mse",
        config_groups={
            "group_0": {
                "targets": ["Linear"],
                "input_activations": {"observer": "static_minmax"},
            }
        },
    )

    scheme = modifier.resolve_quantization_config().config_groups["group_0"]
    assert scheme.input_activations.observer == "mse"


def test_static_fp8_input_uses_minmax():
    modifier = QuantizationModifier(
        config_groups={
            "group_0": {
                "targets": ["Linear"],
                "input_activations": {"type": "float", "num_bits": 8},
            }
        }
    )
    scheme = modifier.resolve_quantization_config().config_groups["group_0"]

    assert scheme.input_activations.dynamic is False
    assert scheme.input_activations.observer == "minmax"


def test_serialized_null_observer_gets_default():
    modifier = QuantizationModifier(
        config_groups={
            "group_0": {
                "targets": ["Linear"],
                "weights": {"observer": None},
                "input_activations": {"observer": None},
                "output_activations": {"observer": None},
            }
        }
    )

    scheme = modifier.resolve_quantization_config().config_groups["group_0"]
    assert scheme.weights.observer == "memoryless_minmax"
    assert scheme.input_activations.observer == "minmax"
    assert scheme.output_activations.observer == "minmax"


def test_nvfp4_without_calibration_defaults_to_mse_settings():
    scheme = preset_name_to_scheme("NVFP4A16", targets=["Linear"])
    scheme.weights.observer = get_default_weight_observer(
        scheme, has_calibration_data=False
    )
    assert scheme.weights.observer == "memoryless_mse"
    mse_defaults = QuantizationMixin._get_weight_observer_defaults(scheme)

    imatrix_scheme = preset_name_to_scheme("NVFP4A16", targets=["Linear"])
    imatrix_scheme.weights.observer = "imatrix_mse"
    imatrix_mse_defaults = QuantizationMixin._get_weight_observer_defaults(
        imatrix_scheme
    )

    assert mse_defaults == imatrix_mse_defaults


def test_nvfp4_legacy_observer_names_are_aliases():
    scheme = preset_name_to_scheme("NVFP4A16", targets=["Linear"])
    for alias, canonical in (
        ("nvfp4_expanded_mse", "memoryless_mse"),
        ("nvfp4_expanded_imatrix", "imatrix_mse"),
    ):
        assert Observer.get_value_from_registry(
            alias
        ) is Observer.get_value_from_registry(canonical)

        scheme.weights.observer = alias
        alias_defaults = QuantizationMixin._get_weight_observer_defaults(scheme)
        scheme.weights.observer = canonical
        assert alias_defaults == QuantizationMixin._get_weight_observer_defaults(scheme)
