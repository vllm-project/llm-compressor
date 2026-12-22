import warnings
from dataclasses import dataclass, fields
from typing import ClassVar

import pytest
from transformers import HfArgumentParser

from llmcompressor.args import DatasetArguments, parse_args
from llmcompressor.args.deprecation import (
    DeprecatedArgument,
    DeprecatedArgumentsMixin,
)


@dataclass
class SimpleArguments(DeprecatedArgumentsMixin):
    deprecated_arguments: ClassVar[dict[str, DeprecatedArgument]] = {
        "old_arg": DeprecatedArgument("Use `new_arg` instead."),
        "old_flag": DeprecatedArgument("It has no effect.", default=True),
        "bare_arg": DeprecatedArgument(),
    }
    new_arg: int | None = None
    old_arg: int | None = None
    old_flag: bool = True
    bare_arg: str | None = None


@dataclass
class ChildArguments(SimpleArguments):
    deprecated_arguments: ClassVar[dict[str, DeprecatedArgument]] = {
        "child_arg": DeprecatedArgument("Use `new_arg` instead."),
    }
    child_arg: int | None = None


@dataclass
class GrandchildArguments(ChildArguments):
    pass


@dataclass
class RemovedArguments(DeprecatedArgumentsMixin):
    # names without a matching field declare removed arguments, which are
    # tolerated with a warning and dropped instead of raising a TypeError
    deprecated_arguments: ClassVar[dict[str, DeprecatedArgument]] = {
        "soft_arg": DeprecatedArgument("Use `new_arg` instead."),
        "removed_arg": DeprecatedArgument("It has no effect."),
        "removed_flag": DeprecatedArgument("It has no effect.", default=True),
    }
    new_arg: int | None = None
    soft_arg: int | None = None


# --- soft deprecated arguments (declared names which are also fields) --- #


@pytest.mark.unit
def test_warns_with_custom_message_when_set():
    with pytest.warns(
        FutureWarning,
        match=r"`old_arg` is deprecated and will be removed in a future release\. "
        r"Use `new_arg` instead\.",
    ) as caught:
        args = SimpleArguments(old_arg=5)

    assert args.old_arg == 5
    assert caught[0].filename == __file__


@pytest.mark.unit
def test_does_not_warn_when_left_at_default():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SimpleArguments()
        SimpleArguments(old_arg=None, old_flag=True, bare_arg=None)
        RemovedArguments()

    assert not caught


@pytest.mark.unit
def test_default_determines_when_warning_fires():
    # `old_flag` defaults to True, so only opting out of it warns
    with pytest.warns(FutureWarning, match="`old_flag` is deprecated"):
        SimpleArguments(old_flag=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SimpleArguments(old_flag=True)

    assert not caught


@pytest.mark.unit
def test_generic_message_without_custom_message():
    with pytest.warns(
        FutureWarning,
        match=r"`bare_arg` is deprecated and will be removed in a future release\.$",
    ):
        SimpleArguments(bare_arg="value")


@pytest.mark.unit
def test_value_is_not_modified():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        args = SimpleArguments(old_arg=5, old_flag=False, bare_arg="value")

    assert args.old_arg == 5
    assert args.old_flag is False
    assert args.bare_arg == "value"
    assert len(caught) == 3


# --- removed arguments (declared names without a backing field) --- #


@pytest.mark.unit
def test_removed_arguments_warn_and_are_dropped_at_construction():
    with pytest.warns(FutureWarning, match="`removed_arg` is deprecated") as caught:
        args = RemovedArguments(removed_arg=5, new_arg=1)

    assert not hasattr(args, "removed_arg")
    assert args.new_arg == 1
    assert caught[0].filename == __file__


@pytest.mark.unit
def test_removed_arguments_warn_without_regard_for_default():
    # unlike soft deprecated arguments, any use of a removed argument warns,
    # since even an explicit default references an argument which no longer
    # exists
    with pytest.warns(FutureWarning, match="`removed_flag` is deprecated"):
        RemovedArguments(removed_flag=False)

    with pytest.warns(FutureWarning, match="`removed_flag` is deprecated"):
        RemovedArguments(removed_flag=True)


@pytest.mark.unit
def test_soft_and_removed_arguments_can_coexist():
    with pytest.warns(FutureWarning) as caught:
        args = RemovedArguments(soft_arg=1, removed_arg=2)

    messages = [str(w.message) for w in caught]
    assert len(messages) == 2
    assert any("`soft_arg` is deprecated" in message for message in messages)
    assert any("`removed_arg` is deprecated" in message for message in messages)

    assert args.soft_arg == 1
    assert not hasattr(args, "removed_arg")


@pytest.mark.unit
def test_mixin_does_not_add_dataclass_fields():
    assert [f.name for f in fields(SimpleArguments)] == [
        "new_arg",
        "old_arg",
        "old_flag",
        "bare_arg",
    ]
    assert [f.name for f in fields(RemovedArguments)] == ["new_arg", "soft_arg"]


# --- declarations shared across the class hierarchy --- #


@pytest.mark.unit
def test_declarations_merge_across_inheritance():
    assert set(ChildArguments.deprecated_arguments) == {
        "old_arg",
        "old_flag",
        "bare_arg",
        "child_arg",
    }
    assert set(GrandchildArguments.deprecated_arguments) == set(
        ChildArguments.deprecated_arguments
    )

    with pytest.warns(FutureWarning, match="`old_arg` is deprecated"):
        ChildArguments(old_arg=1)
    with pytest.warns(FutureWarning, match="`child_arg` is deprecated"):
        ChildArguments(child_arg=2)
    with pytest.warns(FutureWarning, match="`child_arg` is deprecated"):
        GrandchildArguments(child_arg=3)


# --- validation hook --- #


@pytest.mark.unit
def test_validate_is_called_after_warnings():
    events = []

    @dataclass
    class ValidatingArguments(DeprecatedArgumentsMixin):
        deprecated_arguments: ClassVar[dict[str, DeprecatedArgument]] = {
            "old_arg": DeprecatedArgument(),
        }
        old_arg: int | None = None

        def validate(self):
            events.append("validate")

    with pytest.warns(FutureWarning, match="`old_arg` is deprecated"):
        ValidatingArguments(old_arg=1)

    assert events == ["validate"]


# --- parsing paths --- #


@pytest.mark.unit
def test_warns_when_parsed_with_hf_argument_parser():
    parser = HfArgumentParser(ChildArguments)

    with pytest.warns(FutureWarning, match="`old_arg` is deprecated") as caught:
        args = parser.parse_dict({"old_arg": 3})[0]

    assert args.old_arg == 3
    assert len(caught) == 1


@pytest.mark.unit
def test_pop_removed_arguments():
    arguments = {"removed_arg": 5, "soft_arg": 3, "model": "tiny"}

    with pytest.warns(FutureWarning, match="`removed_arg` is deprecated"):
        RemovedArguments.pop_removed_arguments(arguments)

    assert arguments == {"soft_arg": 3, "model": "tiny"}


@pytest.mark.unit
def test_pop_removed_arguments_ignores_soft_and_unknown_names():
    arguments = {"soft_arg": 3, "unknown_arg": 1}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        RemovedArguments.pop_removed_arguments(arguments)

    assert not caught
    assert arguments == {"soft_arg": 3, "unknown_arg": 1}


@pytest.mark.unit
def test_parse_args_warns_for_removed_arguments():
    with pytest.warns(FutureWarning, match="`min_tokens_per_module` is deprecated"):
        model_args, dataset_args, _, _ = parse_args(
            model="tiny",
            dataset="open_platypus",
            min_tokens_per_module=0.2,
        )

    assert not hasattr(dataset_args, "min_tokens_per_module")
    assert model_args.model == "tiny"


# --- DatasetArguments integration --- #


@pytest.mark.unit
def test_dataset_arguments_declare_deprecated_fields():
    assert set(DatasetArguments.deprecated_arguments) == {
        "preprocessing_func",
        "remove_columns",
        "min_tokens_per_module",
        "quantization_aware_calibration",
        "use_eager_attention",
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs,argument",
    [
        ({"remove_columns": ["input"]}, "`remove_columns` is deprecated"),
        (
            {"quantization_aware_calibration": False},
            ("`quantization_aware_calibration` is deprecated"),
        ),
    ],
)
def test_dataset_arguments_warn_for_deprecated_fields(kwargs, argument):
    with pytest.warns(FutureWarning, match=argument):
        DatasetArguments(**kwargs)


@pytest.mark.unit
def test_dataset_arguments_removed_arguments_are_dropped():
    with pytest.warns(FutureWarning) as caught:
        dataset_args = DatasetArguments(
            min_tokens_per_module=0.2, quantization_aware_calibration=False
        )

    messages = [str(w.message) for w in caught]
    assert len(messages) == 2
    assert not hasattr(dataset_args, "min_tokens_per_module")
    assert not hasattr(dataset_args, "quantization_aware_calibration")


@pytest.mark.unit
def test_dataset_arguments_default_construction_does_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        DatasetArguments()

    assert not caught
