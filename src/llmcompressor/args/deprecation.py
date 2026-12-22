"""
Deprecation utilities for dataclass-based argument containers.

Provides a mixin which allows argument dataclasses to declare fields as
deprecated with a minimal amount of code, centralizing the warnings which
would otherwise be duplicated in `__post_init__` implementations or argument
parsing entrypoints.

A declared name which is also a dataclass field is *soft* deprecated: it is
still accepted and stored, and a warning is emitted only when it is set to a
value other than its default. A declared name with no backing field is
*removed*: passing it is tolerated with a warning, but the value is dropped,
so the argument exists only in the `deprecated_arguments` declaration.
"""

import warnings
from dataclasses import dataclass
from typing import Any, ClassVar

# Stacklevel from a `warnings.warn` call in `__post_init__` up to the code
# constructing the dataclass: __post_init__ (1) -> __init__ (2) ->
# _DeprecatedArgumentsMeta.__call__ (3) -> caller (4)
_CALLER_STACKLEVEL = 4

# Sentinel for declared names which are not fields of the class being
# constructed (removed arguments), so that they can be skipped without being
# confused with a soft deprecated field set to None
_UNSET = object()


@dataclass(frozen=True)
class DeprecatedArgument:
    """
    Declaration of a deprecated argument on a dataclass which mixes in
    `DeprecatedArgumentsMixin`.

    :param message: custom message appended to the deprecation warning. If
        empty, a generic message is used
    :param default: value the argument defaults to. For soft deprecated
        arguments (declared names which are also fields) a warning is emitted
        whenever the field is set to any other value, i.e. only when a user
        explicitly passes the deprecated argument. Removed arguments
        (declared names with no backing field) always warn and ignore this
    """

    message: str = ""
    default: Any = None

    def warning_message(self, name: str) -> str:
        prefix = f"`{name}` is deprecated and will be removed in a future release."
        if self.message:
            return f"{prefix} {self.message}"
        return prefix


class _DeprecatedArgumentsMeta(type):
    """
    Metaclass of `DeprecatedArgumentsMixin` which tolerates keyword arguments
    naming removed arguments (declared names with no backing dataclass field)
    when constructing the dataclass, emitting a deprecation warning and
    dropping the value instead of letting the dataclass `__init__` raise a
    TypeError.

    A metaclass is required because the dataclass-generated `__init__` accepts
    only the declared fields, and it is created after `__init_subclass__` runs.
    """

    def __call__(cls, *args, **kwargs):
        field_names = getattr(cls, "__dataclass_fields__", None) or {}
        for name, spec in cls.deprecated_arguments.items():
            if name in kwargs and name not in field_names:
                warnings.warn(
                    spec.warning_message(name),
                    category=FutureWarning,
                    stacklevel=2,  # __call__ (1) -> caller (2)
                )
                del kwargs[name]

        return super().__call__(*args, **kwargs)


class DeprecatedArgumentsMixin(metaclass=_DeprecatedArgumentsMeta):
    """
    Mixin for dataclass argument containers which declares arguments as
    deprecated or removed.

    Deprecated arguments are specified with a minimal `deprecated_arguments`
    mapping of names to `DeprecatedArgument` declarations, which the mixin
    merges with those of any bases:

        @dataclass
        class MyArguments(SomeBaseArguments, DeprecatedArgumentsMixin):
            deprecated_arguments: ClassVar[dict[str, DeprecatedArgument]] = {
                "soft_arg": DeprecatedArgument("Use `new_arg` instead."),
                "removed_arg": DeprecatedArgument("It has no effect."),
            }
            new_arg: int | None = None
            soft_arg: int | None = None

    The behavior of each declaration depends on whether the name is also a
    field of the dataclass:

    * Soft deprecated (name is a field): a `FutureWarning` is emitted whenever
      the field is set to a value other than its declared default; the value
      itself is left untouched.
    * Removed (name is not a field): the argument no longer exists on the
      dataclass. Constructing the dataclass with it emits a `FutureWarning`
      and drops the value, and `pop_removed_arguments` provides the same
      behavior for a kwargs dict before it is parsed (for example by
      `HfArgumentParser.parse_dict`, which rejects unknown keys).

    The mixin owns `__post_init__`, which emits the soft deprecation warnings
    and then calls `validate()`. Subclasses customize validation by overriding
    `validate()` rather than defining their own `__post_init__`, which would
    change the number of stack frames between the caller and the warnings.
    """

    deprecated_arguments: ClassVar[dict[str, DeprecatedArgument]] = {}

    def __init_subclass__(cls: type["DeprecatedArgumentsMixin"], **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # merge declarations from bases with the subclass's own declarations
        inherited: dict[str, DeprecatedArgument] = {}
        for base in cls.__bases__:
            inherited.update(getattr(base, "deprecated_arguments", None) or {})
        own = cls.__dict__.get("deprecated_arguments", None) or {}
        cls.deprecated_arguments = {**inherited, **own}

    @classmethod
    def pop_removed_arguments(
        cls: type["DeprecatedArgumentsMixin"], arguments: dict, stacklevel: int = 2
    ) -> None:
        """
        Pop arguments naming removed arguments (see `DeprecatedArgumentsMixin`)
        from a kwargs dict, warning for each one instead of letting a parser
        reject the dict with an unrecognized-key error.

        :param arguments: kwargs dict to filter in place, for example the
            input of `HfArgumentParser.parse_dict`
        :param stacklevel: stacklevel of the warnings, pointing at the caller
            of this classmethod by default
        """
        field_names = getattr(cls, "__dataclass_fields__", None) or {}
        for name, spec in cls.deprecated_arguments.items():
            if name in arguments and name not in field_names:
                warnings.warn(
                    spec.warning_message(name),
                    category=FutureWarning,
                    stacklevel=stacklevel,
                )
                del arguments[name]

    def __post_init__(self) -> None:
        for name, spec in self.deprecated_arguments.items():
            value = getattr(self, name, _UNSET)
            if value is not _UNSET and value != spec.default:
                warnings.warn(
                    spec.warning_message(name),
                    category=FutureWarning,
                    stacklevel=_CALLER_STACKLEVEL,
                )

        self.validate()

    def validate(self) -> None:
        """
        Raise a ValueError if any argument has an invalid value. Subclasses
        extend this rather than `__post_init__`, so that the deprecation
        warnings above keep pointing at the caller
        """
