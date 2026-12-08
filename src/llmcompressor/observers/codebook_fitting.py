# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""LUT-B codebook fitting used by LLMC observers and quantization algorithms."""

import math

import torch
from compressed_tensors.quantization.quant_args import QuantizationArgs
from compressed_tensors.quantization.utils.lut_b import (
    LUT_B_E8M0_BIAS,
    _lut_b_scale_factors,
    _lut_b_scale_geometry,
    _normalize_lut_b_tiles,
    _scale_exponents_to_tile,
    _lut_b_scale_grid,
    _validate_codebook_shape,
    _validate_lut_b_scales,
    _validate_weight,
    _weight_to_tiles,
)
from llmcompressor.observers.codebook_dp import fit_lut_b_codebooks_dp

LUT_B_FIT_MAX_TILES_PER_CHUNK = 4096
LUT_B_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max


def _tiles_to_scale_blocks(tiles: torch.Tensor, args: QuantizationArgs) -> torch.Tensor:
    """Reshape flat tiles to row-major scale blocks for the fitter."""
    block_n, block_k, scale_n, scale_k, scale_count, _ = _lut_b_scale_geometry(args)
    scale_rows, scale_columns = _lut_b_scale_grid(args)
    return (
        tiles.reshape(-1, block_n, block_k)
        .reshape(-1, scale_rows, scale_n, scale_columns, scale_k)
        .permute(0, 1, 3, 2, 4)
        .reshape(-1, scale_count, scale_n * scale_k)
    )


def _importance_to_tiles(
    importance: torch.Tensor | None,
    weight: torch.Tensor,
    args: QuantizationArgs,
    start: int,
    end: int,
) -> torch.Tensor | None:
    """Get importance scores for a flat range of LUT-B tiles."""
    if importance is None:
        return None

    leading_shape, rows, columns = _validate_weight(weight, args)
    block_n, block_k = args.block_structure
    row_tiles = rows // block_n
    column_tiles = columns // block_k
    leading_tiles = math.prod(leading_shape) if leading_shape else 1
    importance = torch.as_tensor(importance, device=weight.device, dtype=torch.float32)
    if importance.ndim == 1 and importance.numel() == columns:
        column_importance = importance.reshape(1, columns).expand(
            leading_tiles, columns
        )
    elif importance.shape == (*leading_shape, columns):
        column_importance = importance.reshape(leading_tiles, columns)
    elif importance.shape == weight.shape:
        if not torch.isfinite(importance).all():
            raise ValueError("LUT-B importance must contain only finite values")
        if torch.any(importance < 0):
            raise ValueError("LUT-B importance must be non-negative")
        return _weight_to_tiles(importance, args)[start:end]
    else:
        raise ValueError(
            "LUT-B importance must have shape [K], [..., K], or match the weight; "
            f"got {tuple(importance.shape)} for weight {tuple(weight.shape)}"
        )

    if not torch.isfinite(column_importance).all():
        raise ValueError("LUT-B importance must contain only finite values")
    if torch.any(column_importance < 0):
        raise ValueError("LUT-B importance must be non-negative")

    tile_ids = torch.arange(start, end, device=weight.device)
    leading_ids = tile_ids // (row_tiles * column_tiles)
    column_tile_ids = tile_ids % column_tiles
    column_ids = column_tile_ids[:, None] * block_k + torch.arange(
        block_k, device=weight.device
    )
    tile_column_importance = column_importance[leading_ids[:, None], column_ids]
    return (
        tile_column_importance.unsqueeze(1)
        .expand(-1, block_n, -1)
        .reshape(end - start, block_n * block_k)
    )


def _scale_lut_b_tiles(tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize flattened LUT-B tiles and return their E8M0 scales.

    The exponent places each tile's maximum magnitude in
    ``(E4M3_MAX / 2, E4M3_MAX]``, matching the LUT-B online quantizer. The
    returned scale bytes use the E8M0 bias of 127.
    """
    values = tiles.to(torch.float32)
    amax = values.abs().amax(dim=1).clamp_min(torch.finfo(torch.float32).tiny)
    exponent = torch.ceil(torch.log2(amax / LUT_B_E4M3_MAX)).clamp(
        -LUT_B_E8M0_BIAS, LUT_B_E8M0_BIAS
    )
    scales = (exponent + LUT_B_E8M0_BIAS).to(torch.uint8)
    normalized = values * torch.exp2(-exponent).unsqueeze(1)
    return normalized, scales


def _initial_lut_b_scale_exponents(
    tiles: torch.Tensor, args: QuantizationArgs
) -> torch.Tensor:
    """Initialize E8M0 exponents, using a circular max cutoff for multi-scale."""
    _, _, _, _, scale_count, _ = _lut_b_scale_geometry(args)
    if scale_count == 1:
        _, scales = _scale_lut_b_tiles(tiles)
        return scales.to(torch.int32).sub(LUT_B_E8M0_BIAS).reshape(-1, 1)

    maxima = _tiles_to_scale_blocks(tiles, args).abs().amax(dim=-1)
    valid = maxima > 0
    log_maxima = torch.log2(maxima.clamp_min(torch.finfo(torch.float32).tiny))
    phases = log_maxima - torch.floor(log_maxima)
    _, scale_count = maxima.shape
    sorted_phases = torch.sort(torch.where(valid, phases, torch.inf), dim=1).values
    valid_count = valid.sum(dim=1)
    positions = torch.arange(scale_count, device=tiles.device)[None, :]
    safe_count = valid_count.clamp_min(1)[:, None]
    next_position = (positions + 1) % safe_count
    next_phase = sorted_phases.gather(1, next_position)
    gaps = next_phase - sorted_phases
    is_last = positions == (valid_count - 1)[:, None]
    gaps = torch.where(is_last, next_phase + 1.0 - sorted_phases, gaps)
    gaps = torch.where(positions < valid_count[:, None], gaps, -1.0)
    largest_gap = gaps.argmax(dim=1, keepdim=True)
    cut_position = (largest_gap + 1) % safe_count
    cut = sorted_phases.gather(1, cut_position)
    cut = torch.where(valid_count[:, None] > 0, cut, torch.zeros_like(cut))

    exponents = torch.floor(log_maxima - cut)
    exponents = torch.where(valid, exponents, torch.zeros_like(exponents))
    return exponents.clamp(-LUT_B_E8M0_BIAS, LUT_B_E8M0_BIAS).to(torch.int32)


def _lut_b_fit_weights(
    exponents: torch.Tensor,
    args: QuantizationArgs,
    importance: torch.Tensor | None,
) -> torch.Tensor | None:
    """Weight normalized values by scale squared for original-domain DP error."""
    _, _, _, _, scale_count, _ = _lut_b_scale_geometry(args)
    if scale_count == 1 and importance is None:
        return None
    relative_exponents = exponents - exponents.amax(dim=1, keepdim=True)
    squared_scale_weights = torch.exp2(
        _scale_exponents_to_tile(2 * relative_exponents, args).to(torch.float32)
    )
    if importance is not None:
        return importance * squared_scale_weights
    return squared_scale_weights


def _lut_b_tile_errors(
    tiles: torch.Tensor,
    exponents: torch.Tensor,
    centers: torch.Tensor,
    args: QuantizationArgs,
    importance: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute original-domain nearest-center squared error per tile."""
    values = _tiles_to_scale_blocks(tiles, args)
    scales = torch.exp2(exponents.to(torch.float32))
    differences = (
        values[..., None] - scales[:, :, None, None] * centers[:, None, None, :]
    )
    errors = differences.square().amin(dim=-1)
    if importance is not None:
        errors = errors * _tiles_to_scale_blocks(importance, args)
    return errors.sum(dim=(-1, -2))


def _search_lut_b_scale_exponents(
    tiles: torch.Tensor,
    exponents: torch.Tensor,
    centers: torch.Tensor,
    args: QuantizationArgs,
    radius: int,
    importance: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select each scale exponent against fixed centers in the original domain."""
    values = _tiles_to_scale_blocks(tiles, args)
    best_exponents = exponents
    centers = centers.to(torch.float32)
    base_scales = torch.exp2(exponents.to(torch.float32))
    base_differences = (
        values[..., None] - base_scales[:, :, None, None] * centers[:, None, None, :]
    )
    best_errors = base_differences.square().amin(dim=-1)
    if importance is not None:
        scale_block_importance = _tiles_to_scale_blocks(importance, args)
        scale_block_importance = torch.where(
            scale_block_importance.sum(dim=(1, 2), keepdim=True) > 0,
            scale_block_importance,
            torch.ones_like(scale_block_importance),
        )
        best_errors = best_errors * scale_block_importance
    best_errors = best_errors.sum(dim=-1)
    for offset in range(-radius, radius + 1):
        if offset == 0:
            continue
        candidate = (exponents + offset).clamp(-LUT_B_E8M0_BIAS, LUT_B_E8M0_BIAS)
        scales = torch.exp2(candidate.to(torch.float32))
        differences = (
            values[..., None] - scales[:, :, None, None] * centers[:, None, None, :]
        )
        errors = differences.square().amin(dim=-1)
        if importance is not None:
            errors = errors * scale_block_importance
        errors = errors.sum(dim=-1)
        improved = errors < best_errors
        best_errors = torch.where(improved, errors, best_errors)
        best_exponents = torch.where(improved, candidate, best_exponents)
    return best_exponents, best_errors.sum(dim=1)


def _lut_b_scale_fit_iterations(
    args: QuantizationArgs, scale_fit_iterations: int | None
) -> int:
    if scale_fit_iterations is not None:
        if (
            not isinstance(scale_fit_iterations, int)
            or isinstance(scale_fit_iterations, bool)
            or scale_fit_iterations < 0
        ):
            raise ValueError("scale_fit_iterations must be a non-negative integer")
        return scale_fit_iterations
    _, _, _, _, scale_count, _ = _lut_b_scale_geometry(args)
    return int(scale_count > 1)


def _snap_to_e4m3(values: torch.Tensor) -> torch.Tensor:
    finfo = torch.finfo(torch.float8_e4m3fn)
    return (
        values.clamp(min=finfo.min, max=finfo.max)
        .to(torch.float8_e4m3fn)
        .to(torch.float32)
    )


def _fit_codebooks(
    values: torch.Tensor,
    args: QuantizationArgs,
    importance: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fit each LUT-B tile with exact 1D k-means DP."""
    values = values.to(torch.float32).contiguous()
    fit_weights = None
    if importance is not None:
        importance = torch.as_tensor(
            importance, device=values.device, dtype=torch.float32
        )
        try:
            importance = torch.broadcast_to(importance, values.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"LUT-B importance shape {tuple(importance.shape)} cannot broadcast "
                f"to tile values {tuple(values.shape)}"
            ) from exc
        if not torch.isfinite(importance).all():
            raise ValueError("LUT-B importance must contain only finite values")
        if torch.any(importance < 0):
            raise ValueError("LUT-B importance must be non-negative")
        # A tile with no observed activation energy still needs a valid codebook.
        importance = torch.where(
            importance.sum(dim=1, keepdim=True) > 0,
            importance,
            torch.ones_like(importance),
        )
        fit_weights = importance / importance.amax(dim=1, keepdim=True).clamp_min(
            torch.finfo(torch.float32).tiny
        )
        fit_weights = fit_weights.contiguous()

    codebook_size = 1 << args.num_bits
    centers = (
        _snap_to_e4m3(fit_lut_b_codebooks_dp(values, codebook_size, fit_weights))
        .sort(dim=1)
        .values
    )
    return centers.to(torch.float8_e4m3fn)


def _prepare_codebooks(
    codebooks: torch.Tensor,
    tile_shape: tuple[int, ...],
    args: QuantizationArgs,
) -> torch.Tensor:
    _validate_codebook_shape(codebooks, tile_shape, args)
    if codebooks.device.type == "meta":
        return codebooks.to(torch.float8_e4m3fn)
    return (
        _snap_to_e4m3(codebooks.to(torch.float32))
        .sort(dim=-1)
        .values.to(torch.float8_e4m3fn)
    )


@torch.no_grad()
def fit_lut_b_codebook(
    weight: torch.Tensor,
    args: QuantizationArgs,
    codebooks: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    *,
    importance: torch.Tensor | None = None,
    scale_fit_iterations: int | None = None,
    max_tiles_per_chunk: int = LUT_B_FIT_MAX_TILES_PER_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit E4M3 LUT-B codebooks and E8M0 scales for ``weight``.

    ``sub_block_structure`` defines the sub-block granularity inside each
    codebook tile. With one scale per tile, LUT-B fits one DP codebook at the
    usual amax scale. With multiple scales, the default is one provisional DP
    fit, a per-scale exponent search over offsets ±2, and a final DP fit.
    ``scale_fit_iterations`` is an algorithm option rather than serialized
    quantization metadata. When omitted, the default is zero for one scale per
    tile and one for multiple scales. Zero performs one DP fit without scale
    search; one performs the provisional fit, a ±2 search, and a final fit.
    Further iterations perform another ±1 search and DP fit.

    Multiple scales are stored on a trailing, row-major scale-block axis; the
    single-scale layout keeps its existing shape.
    Supplied scales are held fixed. Supplied codebooks are used after E4M3
    rounding and sorting, and can score scale candidates when scales are omitted.
    """
    block_n, block_k = args.block_structure
    codebook_size = 1 << args.num_bits
    _, _, _, _, scale_count, _ = _lut_b_scale_geometry(args)
    scale_shape_tail = () if scale_count == 1 else (scale_count,)
    fit_iterations = _lut_b_scale_fit_iterations(args, scale_fit_iterations)

    leading_shape, rows, columns = _validate_weight(weight, args)
    row_tiles = rows // block_n
    column_tiles = columns // block_k
    tile_shape = (*leading_shape, row_tiles, column_tiles)

    if max_tiles_per_chunk <= 0:
        raise ValueError("max_tiles_per_chunk must be positive")
    if codebooks is not None:
        if codebooks.device != weight.device:
            raise ValueError("LUT-B weight and codebooks must be on the same device")
        codebooks = _prepare_codebooks(codebooks, tile_shape, args)
    if scales is not None:
        _validate_lut_b_scales(scales, tile_shape, weight.device, args)

    if weight.device.type == "meta":
        if codebooks is None:
            codebooks = torch.empty(
                *tile_shape,
                codebook_size,
                dtype=torch.float8_e4m3fn,
                device=weight.device,
            )
        if scales is None:
            scales = torch.empty(
                *tile_shape,
                *scale_shape_tail,
                dtype=torch.uint8,
                device=weight.device,
            )
        return codebooks, scales

    fitted_codebooks = torch.empty(
        *tile_shape,
        codebook_size,
        dtype=torch.float8_e4m3fn,
        device=weight.device,
    )
    fitted_scales = (
        scales
        if scales is not None
        else torch.empty(
            *tile_shape,
            *scale_shape_tail,
            dtype=torch.uint8,
            device=weight.device,
        )
    )

    tiles = _weight_to_tiles(weight, args)
    flat_codebooks = (
        codebooks.reshape(-1, codebook_size) if codebooks is not None else None
    )
    flat_fitted_codebooks = fitted_codebooks.reshape(-1, codebook_size)
    flat_fitted_scales = fitted_scales.reshape(-1, scale_count)
    flat_supplied_scales = (
        scales.reshape(-1, scale_count) if scales is not None else None
    )
    fit_iterations = fit_iterations if scales is None else 0
    chunk_size = (
        min(max_tiles_per_chunk, 256) if fit_iterations else max_tiles_per_chunk
    )

    for start in range(0, tiles.shape[0], chunk_size):
        end = min(start + chunk_size, tiles.shape[0])
        raw_values = tiles[start:end].to(torch.float32)
        if flat_supplied_scales is None:
            exponents = _initial_lut_b_scale_exponents(raw_values, args)
        else:
            exponents = flat_supplied_scales[start:end].to(torch.int32)
            exponents = exponents - LUT_B_E8M0_BIAS

        values = _normalize_lut_b_tiles(raw_values, exponents, args)
        chunk_importance = _importance_to_tiles(importance, weight, args, start, end)
        if flat_codebooks is None:
            fit_weights = _lut_b_fit_weights(exponents, args, chunk_importance)
            centers = _fit_codebooks(values, args, importance=fit_weights)
            centers = centers.to(torch.float32)
        else:
            centers = flat_codebooks[start:end].to(torch.float32)

        for iteration in range(fit_iterations):
            radius = 2 if iteration == 0 else 1
            exponents, fixed_center_errors = _search_lut_b_scale_exponents(
                raw_values,
                exponents,
                centers,
                args,
                radius,
                importance=chunk_importance,
            )
            if flat_codebooks is None:
                values = _normalize_lut_b_tiles(raw_values, exponents, args)
                fit_weights = _lut_b_fit_weights(exponents, args, chunk_importance)
                proposed_centers = _fit_codebooks(
                    values, args, importance=fit_weights
                )
                proposed_centers = proposed_centers.to(torch.float32)
                proposed_errors = _lut_b_tile_errors(
                    raw_values,
                    exponents,
                    proposed_centers,
                    args,
                    importance=chunk_importance,
                )
                improved = proposed_errors <= fixed_center_errors
                centers = torch.where(improved[:, None], proposed_centers, centers)

        if flat_supplied_scales is None:
            flat_fitted_scales[start:end] = (exponents + LUT_B_E8M0_BIAS).to(
                torch.uint8
            )

        flat_fitted_codebooks[start:end] = centers

    return fitted_codebooks, fitted_scales
