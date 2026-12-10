#!/usr/bin/env python
"""Benchmark the cost of ``observed.unsqueeze(0)`` in the moving-average MSE
observer.

``MovingAverageMSEObserver.update_statistics_from_observed`` processes a
calibration batch of shape ``(num_observations, *qparam_shape, group_size)``
in one of two modes:

* **per-token** (default, ``averaging_constant < 1``): the observer runs
  ``_grid_search_observer(observed.unsqueeze(0), ...)``. The leading singleton
  makes the search reduce over each quantization group only, returning one
  optimal range per observation; ``ema_reduce`` then folds the per-token
  ranges into the running average once per token.
* **whole-batch** (``averaging_constant >= 1``, no unsqueeze): the observer
  runs ``_grid_search_observer(observed, ...)``, which reduces over every
  observation as well, returning one optimal range per quantization group.

Both modes perform the same per-element fake-quantize work per grid
candidate, but they differ in reduction shape, bookkeeping size, eager
early-exit behavior (patience is per qparam), and Triton kernel selection
(packed per-qparam kernel vs split kernel with a partial-error buffer).

This script measures wall time and peak CUDA memory for both modes:

1. the raw grid search, for the eager and Triton backends separately, and
2. the public ``update_statistics_from_observed`` method (default dispatch).

It also counts how many grid candidates the eager backend actually evaluates
(patience early-exit), which is the main source of eager timing differences
between the two modes.

Example::

    python benchmarks/bench_mse_unsqueeze.py --device cuda --dtype bfloat16

    # control: force the eager backend to scan the full grid in both modes
    python benchmarks/bench_mse_unsqueeze.py --patience 0

    # heavy-tailed activations (outliers), the usual case for real models
    python benchmarks/bench_mse_unsqueeze.py --outlier-frac 0.01

    # [1, very_large_num_tokens, 4096] batches: shows the per-token
    # bookkeeping scaling with tokens x groups
    python benchmarks/bench_mse_unsqueeze.py --large --reps 5
"""

from __future__ import annotations

import argparse
import statistics
import warnings

import torch
from compressed_tensors.quantization.quant_args import QuantizationArgs
from compressed_tensors.utils.impl_backend import ImplBackend

from llmcompressor.observers import Observer
from llmcompressor.observers import grid_search as grid_search_mod
from llmcompressor.observers.helpers import ema_reduce, flatten_for_calibration

MIB = 1024**2

# (label, strategy, tokens, hidden, group_size)
CONFIGS = [
    ("group128-t512", "group", 512, 4096, 128),
    ("group128-t2048", "group", 2048, 4096, 128),
    ("group128-t8192", "group", 8192, 4096, 128),
    ("group16-t2048", "group", 2048, 4096, 16),
    ("tensor-t2048", "tensor", 2048, 4096, None),
]

# shapes of the form [1, very_large_num_tokens, hidden]: after flattening,
# num_observations == very_large_num_tokens, so the per-token bookkeeping
# (tokens x groups statistics buffers and ema_reduce temporaries) grows to
# MB/GB scale the default configs cannot show. Gated behind --large.
LARGE_CONFIGS = [
    ("group128-t32768", "group", 32768, 4096, 128),
    ("group128-t131072", "group", 131072, 4096, 128),
    ("group128-t262144", "group", 262144, 4096, 128),
    ("group16-t65536", "group", 65536, 4096, 16),
    ("group16-t131072", "group", 131072, 4096, 16),
    # observed.numel() == 2**31 exactly: the largest size the Triton kernels'
    # int32 offset arithmetic can address (verified in isolation)
    ("group128-t524288", "group", 524288, 4096, 128),
    # observed.numel() == 2**32: with the kernels' original int32 offset
    # arithmetic both Triton modes crashed with a CUDA illegal memory access;
    # since the int64 offset fix they should complete. The benchmark still
    # reports any hard CUDA error and stops, since the context is unusable
    # afterwards (e.g. an OOM on a smaller GPU at this size).
    ("group128-t1048576", "group", 1048576, 4096, 128),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="dtype of the observed activations (default: bfloat16)",
    )
    parser.add_argument("--num-bits", type=int, default=8, help="default: 8")
    parser.add_argument("--reps", type=int, default=10, help="timed reps (default 10)")
    parser.add_argument("--warmup", type=int, default=3, help="warmup calls (default 3)")
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="override observer patience; 0 disables the eager early-exit so both "
        "modes scan the full grid (a useful control)",
    )
    parser.add_argument(
        "--outlier-frac",
        type=float,
        default=0.0,
        help="fraction of elements scaled by --outlier-scale (default 0, i.e. pure "
        "Gaussian; real activations are heavy-tailed, which moves where the grid "
        "search stops improving)",
    )
    parser.add_argument("--outlier-scale", type=float, default=10.0)
    parser.add_argument(
        "--configs",
        default=None,
        help="comma-separated config labels to run (default: all)",
    )
    parser.add_argument(
        "--large",
        action="store_true",
        help="add very-large-token-count configs ([1, N, 4096] batches with N up "
        "to 2**20), where the per-token buffers scale with tokens x groups",
    )
    return parser.parse_args()


def make_args(strategy: str, group_size: int | None, num_bits: int, kwargs: dict):
    return QuantizationArgs(
        num_bits=num_bits,
        strategy=strategy,
        symmetric=False,
        group_size=group_size,
        observer="mse",
        observer_kwargs=dict(kwargs),
    )


def make_observer(strategy, group_size, num_bits, observer_kwargs=None):
    args = make_args(strategy, group_size, num_bits, observer_kwargs or {})
    with warnings.catch_warnings():
        # resolve_averaging_constant warns when averaging_constant is set
        # explicitly; that is intentional here (>= 1 selects the whole-batch
        # branch of update_statistics_from_observed, i.e. no unsqueeze)
        warnings.simplefilter("ignore")
        return Observer.load_from_registry("mse", base_name="input", args=args)


def make_batch(tokens: int, hidden: int, dtype: torch.dtype, device: str, cli) -> torch.Tensor:
    torch.manual_seed(0)
    batch = torch.randn(1, tokens, hidden, dtype=dtype, device=device)
    if cli.outlier_frac > 0:
        outliers = torch.rand(1, tokens, hidden, device=device) < cli.outlier_frac
        batch = torch.where(outliers, batch * cli.outlier_scale, batch)
    return batch.to(dtype)


def search_call_kwargs(observer: Observer, observed: torch.Tensor) -> dict:
    """The exact call update_statistics_from_observed makes to the grid search."""
    return dict(
        observed=observed,
        args=observer.args,
        maxshrink=observer.maxshrink,
        patience=observer.patience,
        grid=observer.grid,
        norm=observer.norm,
        expand=observer.expand,
        magnitude_normalization=observer.magnitude_normalization,
        grid_type=observer.grid_type,
    )


def eager_candidates_evaluated(observer: Observer, observed: torch.Tensor) -> tuple[int, int]:
    """Run the eager search once; return (evaluated, total) grid candidates."""
    calls = 0
    orig = grid_search_mod._calculate_observer_error_eager

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    grid_search_mod._calculate_observer_error_eager = counting
    try:
        ImplBackend.call("_grid_search_observer", **search_call_kwargs(observer, observed))
    finally:
        grid_search_mod._calculate_observer_error_eager = orig
    total = len(
        grid_search_mod._make_grid_points(
            observer.maxshrink, observer.grid, observer.grid_type
        )
    )
    return calls, total


def bench_ms(fn, warmup: int, reps: int) -> tuple[float, float]:
    """Per-call CUDA-event timing. Returns (median, min) in milliseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), min(samples)


def bench_ms_amortized(fn, warmup: int, reps: int) -> float:
    """Span timing for sub-millisecond ops. Returns mean milliseconds/call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def peak_extra_bytes(fn) -> int:
    """Peak CUDA memory allocated by one call, above the live pre-call state."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def format_mem(num_bytes: int, reference: int | None = None) -> str:
    if num_bytes < MIB:
        text = f"{num_bytes / 1024:6.0f} KiB"
    else:
        text = f"{num_bytes / MIB:6.1f} MiB"
    if reference:
        text += f" ({num_bytes / reference:4.2f}x inp)"
    return text


def run_config(label, strategy, tokens, hidden, group_size, cli):
    device = cli.device
    dtype = getattr(torch, cli.dtype)
    patience_override = {"patience": cli.patience} if cli.patience is not None else {}

    observer = make_observer(strategy, group_size, cli.num_bits, patience_override)
    batch = make_batch(tokens, hidden, dtype, device, cli)
    observed = flatten_for_calibration(batch, "input", observer.args)
    observed_4d = observed.unsqueeze(0)  # a view: no copy, no extra memory
    input_bytes = observed.numel() * observed.element_size()
    num_tokens = observed.shape[0]
    num_groups = observed.numel() // (num_tokens * observed.shape[-1])
    total_candidates = len(
        grid_search_mod._make_grid_points(
            observer.maxshrink, observer.grid, observer.grid_type
        )
    )

    print("=" * 100)
    print(
        f"config {label}: strategy={strategy} tokens={tokens} hidden={hidden} "
        f"group_size={group_size} dtype={cli.dtype}"
    )
    print(
        f"  observed {tuple(observed.shape)} ({observed.numel() * observed.element_size() / MIB:.1f} MiB)"
        f" | {num_tokens} observations x {num_groups} qparam groups"
        f" | grid: {total_candidates} {observer.grid_type} candidates, patience={observer.patience}"
        f", norm={observer.norm}, expand={observer.expand}"
    )
    print(
        f"  per-token bookkeeping (tokens x groups fp32): "
        f"{num_tokens * num_groups * 4 / MIB:.1f} MiB per tensor"
    )
    print("-" * 100)
    print(
        f"{'backend':8} {'mode':16} {'candidates':>10} "
        f"{'median ms':>10} {'min ms':>9} {'peak extra mem':>15}"
    )

    variants = [
        ("eager", "with unsqueeze", observed_4d),
        ("eager", "whole batch", observed),
        ("triton", "with unsqueeze", observed_4d),
        ("triton", "whole batch", observed),
    ]
    try:
        for backend, mode, tensor in variants:
            fn_name = {"eager": "_grid_search_observer", "triton": "_grid_search_observer_triton"}[
                backend
            ]

            def run():
                ImplBackend.call(fn_name, **search_call_kwargs(observer, tensor))

            if backend == "eager":
                evaluated, _ = eager_candidates_evaluated(observer, tensor)
                candidate_str = f"{evaluated:4}/{total_candidates}"
            else:
                # triton always scans the full grid (patience is eager-only)
                candidate_str = f"{total_candidates:4}/{total_candidates}*"

            median_ms, min_ms = bench_ms(run, cli.warmup, cli.reps)
            extra = peak_extra_bytes(run)
            print(
                f"{backend:8} {mode:16} {candidate_str:>10} "
                f"{median_ms:10.2f} {min_ms:9.2f} {format_mem(extra, input_bytes):>24}"
            )
    except RuntimeError as err:
        # an illegal memory access (int32 offset overflow past 2**31 observed
        # elements) or an OOM both surface as RuntimeError and leave the CUDA
        # context unusable, so stop the whole benchmark after reporting it
        print(f"{backend:8} {mode:16} {'':>10} {'--- CRASH ---':>10}")
        print(f"    {err}")
        print("    CUDA context is unusable after this error; stopping the benchmark.")
        return False

    # ---- public method: production dispatch (triton on CUDA) -----------------
    print("-" * 100)
    print("update_statistics_from_observed (public method, default dispatch):")

    per_token_obs = make_observer(strategy, group_size, cli.num_bits, patience_override)
    batch_obs = make_observer(
        strategy,
        group_size,
        cli.num_bits,
        {"averaging_constant": 1.0, **patience_override},
    )

    def per_token_call():
        per_token_obs.update_statistics_from_observed(observed)

    def whole_batch_call():
        batch_obs.update_statistics_from_observed(observed)

    try:
        median_pt, min_pt = bench_ms(per_token_call, cli.warmup, cli.reps)
        extra_pt = peak_extra_bytes(per_token_call)
        median_wb, min_wb = bench_ms(whole_batch_call, cli.warmup, cli.reps)
        extra_wb = peak_extra_bytes(whole_batch_call)
        print(
            f"  {'mode':34} {'median ms':>9} {'min ms':>8} {'peak extra mem':>23}\n"
            f"  {'per-token (default: unsq + ema)':34} {median_pt:9.2f} {min_pt:8.2f} "
            f"{format_mem(extra_pt, input_bytes):>23}\n"
            f"  {'whole-batch (avg_const=1: no unsq)':34} {median_wb:9.2f} {min_wb:8.2f} "
            f"{format_mem(extra_wb, input_bytes):>23}"
        )

        # ---- isolated ema_reduce cost (per-token mode only) ------------------
        per_token_min, per_token_max = ImplBackend.call(
            "_grid_search_observer_triton", **search_call_kwargs(observer, observed_4d)
        )
        prior_min = per_token_obs.min_vals.clone()
        prior_max = per_token_obs.max_vals.clone()

        def ema_call():
            ema_reduce(prior_min, per_token_min, per_token_obs.avg_constant)
            ema_reduce(prior_max, per_token_max, per_token_obs.avg_constant)

        ema_ms = bench_ms_amortized(ema_call, cli.warmup, 50)
        ema_extra = peak_extra_bytes(ema_call)
        print(
            f"  {'isolated 2x ema_reduce (per-token)':34} {ema_ms:9.2f} {'':8} "
            f"{format_mem(ema_extra, input_bytes):>23}"
        )
    except RuntimeError as err:
        print(f"    method benchmark crashed: {err}")
        print("    CUDA context is unusable after this error; stopping the benchmark.")
        return False
    return True


def run_api_probe(cli):
    """Literal API reading: method(observed) vs method(observed.unsqueeze(0)).

    The observer already applies ``unsqueeze(0)`` internally, so an unsqueezed
    argument is unsqueezed again: the grid search sees the same reduction
    shapes and the cost is identical. Only the EMA semantics change (the whole
    batch is folded as a single token).
    """
    tokens, hidden, group_size = 2048, 4096, 128
    dtype = getattr(torch, cli.dtype)
    observer = make_observer("group", group_size, cli.num_bits)
    batch = make_batch(tokens, hidden, dtype, cli.device, cli)
    observed = flatten_for_calibration(batch, "input", observer.args)

    results = {}
    for mode, tensor in (("observed", observed), ("observed.unsqueeze(0)", observed.unsqueeze(0))):
        probe = make_observer("group", group_size, cli.num_bits)
        fn = lambda: probe.update_statistics_from_observed(tensor)
        median_ms, min_ms = bench_ms(fn, cli.warmup, cli.reps)
        extra = peak_extra_bytes(fn)
        results[mode] = (median_ms, min_ms, extra, tuple(probe.min_vals.shape))

    print("=" * 100)
    print("API probe: what the caller passes to update_statistics_from_observed")
    print("-" * 100)
    for mode, (median_ms, min_ms, extra, stats_shape) in results.items():
        print(
            f"  {mode:26} median {median_ms:7.2f} ms  min {min_ms:7.2f} ms  "
            f"peak extra {format_mem(extra)}  -> min_vals shape {stats_shape}"
        )
    print(
        "  note: both calls run the identical per-token grid search (the method\n"
        "  unsqueezes again internally); they differ only in EMA semantics --\n"
        "  the unsqueezed argument folds the whole batch as one token and leaves\n"
        "  a spurious token dimension in the retained statistics."
    )


def main():
    cli = parse_args()
    if cli.device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("this benchmark requires a CUDA device")

    torch.manual_seed(0)
    props = torch.cuda.get_device_properties(0)
    print(f"# {torch.__version__} | {props.name} | dtype={cli.dtype} | reps={cli.reps}")
    all_configs = CONFIGS + (LARGE_CONFIGS if cli.large else [])
    selected = cli.configs.split(",") if cli.configs else None
    for label, strategy, tokens, hidden, group_size in all_configs:
        if selected and label not in selected:
            continue
        if not run_config(label, strategy, tokens, hidden, group_size, cli):
            print(
                "\nNOTE: the search hit a hard CUDA error. Before the int64\n"
                "offset fix, both Triton modes crashed with an illegal memory\n"
                "access once observed.numel() exceeded 2**31 elements (~524k\n"
                "tokens at hidden 4096 in bf16); the eager backend works at\n"
                "those sizes but needs ~5x the input size in transient fp32\n"
                "memory, so smaller GPUs can hit an OOM instead."
            )
            return
    run_api_probe(cli)


if __name__ == "__main__":
    main()
