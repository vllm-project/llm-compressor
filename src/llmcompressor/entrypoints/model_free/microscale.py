from collections import defaultdict
from typing import Collection, Iterable, Mapping

from compressed_tensors.quantization import (
    QuantizationConfig,
    QuantizationScheme,
    QuantizationStrategy,
)

from llmcompressor.observers.fused_mappings import (
    FUSED_MODULE_NAMES_BY_LEAF,
    resolve_fused_names,
)

__all__ = [
    "has_microscale_scheme",
    "is_microscale_scheme",
    "get_fused_names",
    "get_job_fused_names",
]


def is_microscale_scheme(scheme: QuantizationScheme) -> bool:
    assert scheme.weights is not None
    return scheme.weights.strategy == QuantizationStrategy.TENSOR_GROUP


def has_microscale_scheme(config: QuantizationConfig) -> bool:
    return any(is_microscale_scheme(scheme) for scheme in config.config_groups.values())


def get_fused_names(tensor_names: Iterable[str]) -> list[dict[str, str]]:
    """
    Find the fused weight groups among checkpoint weight names, as defined by
    FUSED_MODULE_MAPPINGS. Weights are only grouped with siblings under the same
    parent module, so weights of different layers or experts are never fused.

    :param tensor_names: checkpoint tensor names. Only ".weight" tensors are
        considered
    :return: one dict per fused group, mapping each layer name (e.g. "q_proj")
        to its weight name. The first entry is the group's primary weight
    """
    layers_by_parent: dict[str, dict[str, str]] = defaultdict(dict)
    for tensor_name in tensor_names:
        if not tensor_name.endswith(".weight"):
            continue
        module_name = tensor_name.removesuffix(".weight")
        for layer_name in FUSED_MODULE_NAMES_BY_LEAF.get(
            module_name.rsplit(".", 1)[-1], ()
        ):
            if module_name == layer_name:
                parent = ""
            elif module_name.endswith(f".{layer_name}"):
                parent = module_name.removesuffix(f".{layer_name}")
            else:
                continue
            layers_by_parent[parent][layer_name] = tensor_name

    fused_groups = []
    grouped_names: set[str] = set()
    for parent in sorted(layers_by_parent):
        layers = layers_by_parent[parent]
        for group in resolve_fused_names(layers.keys()):
            fused_group = {name: layers[name] for name in group}
            if not grouped_names.isdisjoint(fused_group.values()):
                raise ValueError(
                    f"Weights in fused group {list(fused_group.values())} "
                    "also belong to another fused group"
                )
            grouped_names.update(fused_group.values())
            fused_groups.append(fused_group)

    return fused_groups


def get_job_fused_names(
    tensor_names: Iterable[str],
    quantized_names: Collection[str],
    checkpoint_names: Collection[str] | None = None,
    checkpoint_groups: Iterable[Mapping[str, str]] | None = None,
) -> list[dict[str, str]]:
    """
    Find the fused groups among the weights one job quantizes. A group whose
    weights are all in the checkpoint comes from `checkpoint_groups`, which are
    resolved with every weight of the checkpoint, ignored ones and those of
    other shards included, as vLLM packs them. A group with a weight the job
    created, such as an expert split from a fused tensor or a weight an earlier
    converter wrote, is resolved among the job's tensors, as is every group
    without `checkpoint_names`, so it is complete only when the job holds all
    of its members, as it always does for split experts. Each group keeps its
    quantized members, which share one global scale

    :param tensor_names: names of the job's tensors
    :param quantized_names: names of the weights the job quantizes
    :param checkpoint_names: names of all tensors in the checkpoint
    :param checkpoint_groups: `get_fused_names` of `checkpoint_names`, resolved
        here if not given
    :return: the quantized members of each group that has at least two
    """
    fused_groups = get_fused_names(tensor_names)
    if checkpoint_names is not None:
        if checkpoint_groups is None:
            checkpoint_groups = get_fused_names(checkpoint_names)
        fused_groups = [
            group
            for group in fused_groups
            if any(name not in checkpoint_names for name in group.values())
        ]
        job_grouped = {name for group in fused_groups for name in group.values()}
        fused_groups += [
            dict(group)
            for group in checkpoint_groups
            if job_grouped.isdisjoint(group.values())
        ]

    groups = []
    for fused_group in fused_groups:
        members = {
            layer: name
            for layer, name in fused_group.items()
            if name in quantized_names
        }
        if len(members) > 1:
            groups.append(members)
    return groups
