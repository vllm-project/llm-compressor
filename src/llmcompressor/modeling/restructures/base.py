"""Restructure interface and helpers for describing restructured tensors lazily."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable

from compressed_tensors.offload.store import TensorStore
from torch.nn import Module, Parameter


class ModuleRestructure(ABC):
    """Restructure the model once, before modifier initialization and tracing.

    The model is restructured on meta. Rather than repeating the conversion on real
    weights for every subgraph, a restructure describes the tensors of the modules
    it creates as functions of the original tensors (``TensorStore.derive``). The
    store evaluates those functions when the new modules are onloaded.

    Temporary restructures (such as offset norm conversion) register a finalizer
    with ``TensorStore.add_finalizer``, which restores the original module when the
    converted module leaves its final onload scope.
    """

    @abstractmethod
    def apply(self, model: Module, store: TensorStore) -> Module:
        """Restructure the meta model and return its possibly replaced root"""


def replace_module_references(model: Module, source: Module, target: Module) -> Module:
    """Replace a module, including every shared alias and the root itself."""
    if model is source:
        return target
    if source is not target:
        for parent in list(model.modules()):
            for name, child in parent._modules.items():
                if child is source:
                    parent._modules[name] = target
    return model


def derive_module(
    store: TensorStore,
    module: Module,
    convert: Callable[[Module], Module],
) -> Module:
    """Convert ``module`` on meta, and describe the converted tensors lazily.

    ``convert`` is the existing module-level conversion (for example decompression
    or MoE linearization). It runs twice, from the same code: once now on meta to
    produce the target structure, and once per onload scope on real tensors to
    produce the target's values. Conversions may be in place or return new modules.

    :param store: store holding the homes of ``module``'s tensors
    :param module: meta module to convert
    :param convert: conversion from source module to target module
    :return: converted (target) module
    """
    template = copy.deepcopy(module)  # meta skeleton for rebuilding the source
    sources = [
        (prefix, name, home)
        for prefix, submodule in module.named_modules()
        for name, home in store.homes(submodule).items()
    ]

    target = convert(module)

    # slots which conversion removed no longer have a value; slots it created (or
    # replaced) are described by the derivation below
    outputs = {}
    for prefix, submodule in target.named_modules():
        names = {*submodule._parameters, *submodule._buffers}
        for name in set(store.homes(submodule)) - names:
            store.unregister(submodule, name)
        for name in names:
            if getattr(submodule, name) is not None and not _is_unchanged(
                store, submodule, name, sources
            ):
                outputs[_join(prefix, name)] = (submodule, name)

    def fn(*tensors):
        source = copy.deepcopy(template)
        for (prefix, name, _), tensor in zip(sources, tensors):
            setattr_tensor(source.get_submodule(prefix), name, tensor)
        converted = convert(source)
        return {key: _get_tensor(converted, key) for key in outputs}

    store.derive(fn, [home for *_, home in sources], outputs)
    return target


def setattr_tensor(module: Module, name: str, tensor):
    if name in module._parameters:
        current = module._parameters[name]
        module._parameters[name] = Parameter(tensor, current.requires_grad)
    else:
        module._buffers[name] = tensor


def _is_unchanged(store, submodule, name, sources) -> bool:
    home = store.home(submodule, name)
    return home is not None and any(home is source for *_, source in sources)


def _get_tensor(module: Module, key: str):
    prefix, _, name = key.rpartition(".")
    return getattr(module.get_submodule(prefix), name)


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name
