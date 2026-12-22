import torch
from compressed_tensors.offload import disable_onloading
from compressed_tensors.transform import TransformBase, TransformLocation

__all__ = ["estimate_online_rotation_scratch"]


def _rotated_width(module: torch.nn.Module, transform: TransformBase) -> int | None:
    """
    Width of the activation an online transform rotates, or None when it cannot
    be inferred from the module the transform is attached to

    :param module: module the transform is attached to
    :param transform: online transform attached to the module
    :return: width of the rotated activation
    """
    match TransformLocation(transform.args.location):
        case TransformLocation.INPUT:
            # the module's input is rotated
            if isinstance(module, torch.nn.Linear):
                return module.in_features
        case TransformLocation.OUTPUT:
            # the module's output is rotated
            if isinstance(module, torch.nn.Linear):
                return module.out_features
        case TransformLocation.Q_ATTN:
            # the query states are rotated, which the q projection produces
            q_proj = getattr(module, "q_proj", None)
            if isinstance(q_proj, torch.nn.Linear):
                return q_proj.out_features
        case TransformLocation.K_CACHE:
            # the key states are rotated, which the k projection produces
            k_proj = getattr(module, "k_proj", None)
            if isinstance(k_proj, torch.nn.Linear):
                return k_proj.out_features
    return None


def estimate_online_rotation_scratch(module: torch.nn.Module, num_tokens: int) -> int:
    """
    Estimate the activation memory the online transforms attached to a module
    allocate while rotating its activations: an upcast copy of the rotated
    value, the rotated result, and a downcast copy of it. The transform
    weights are parameters of the model, which the weight estimates of the
    sequential pipeline already account for

    :param module: module belonging to the subgraph being calibrated
    :param num_tokens: number of calibration tokens, including padding
    :return: scratch bytes
    """
    with disable_onloading():
        value = next(module.parameters(), None)
        value_size = value.dtype.itemsize if isinstance(value, torch.Tensor) else None

        scratch = 0
        for transform in module.children():
            if not (
                isinstance(transform, TransformBase) and transform.args.is_online()
            ):
                continue

            width = _rotated_width(module, transform)
            if width is None:
                continue

            # the rotated value is upcast to the transform precision, rotated,
            # and cast back to the value's dtype
            precision = transform.weight.dtype.itemsize
            value_size = value_size or precision
            scratch += num_tokens * width * (2 * precision + value_size)

    return scratch
