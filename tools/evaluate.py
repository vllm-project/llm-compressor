#!/usr/bin/env python3
"""Run simple AIPerf presets for LLM evaluation, or summarize saved runs.

This tool wraps `aiperf <https://github.com/ai-dynamo/aiperf>`_ to benchmark a
model served over HTTP (typically vLLM) with sensible presets for two common
speculative-decoding evaluation modes:

- ``acceptance``: measure speculative-decoding acceptance length and
  per-position acceptance rates on SPEED-Bench (or another AIPerf dataset).
- ``speedup``: measure throughput/latency speedups across a concurrency sweep.
- ``summarize``: re-validate an existing output directory and regenerate the
  acceptance CSVs without running anything.

Each run writes its artifacts under ``--output-artifact-dir``::

    <output-artifact-dir>/
        eval_command.txt               # provenance: timestamp, git SHA, versions
        <dataset>/
            aiperf_command.txt         # the exact aiperf invocation used
            profile_export_aiperf.json # AIPerf summary report
            profile_export.jsonl       # per-request raw records (acceptance mode)
        acceptance.csv                 # one overall row per dataset (acceptance)
        acceptance_by_prompt_length.csv  # per-bucket acceptance rows

Usage examples
--------------
Run the acceptance preset on SPEED-Bench qualitative (the default dataset for
``acceptance``)::

    python tools/evaluate.py acceptance --output-artifact-dir out/acceptance \
        --model "meta-llama/Llama-3.1-8B-Instruct" --url http://localhost:8000

Run the speedup preset on humaneval (the default dataset for ``speedup``)::

    python tools/evaluate.py speedup --output-artifact-dir out/speedup \
        --model "meta-llama/Llama-3.1-8B-Instruct" --url http://localhost:8000

Summarize an existing acceptance run (no server required)::

    python tools/evaluate.py summarize --output-artifact-dir out/acceptance

Extra flags are forwarded to ``aiperf profile``. Use canonical long names;
``--config``/``-f`` and other YAML-only options are rejected here — run
``aiperf profile`` directly if you need them. Benchmark commands fail loudly:
the exit code is non-zero if any dataset fails or the output fails validation.

Requirements: ``aiperf`` must be installed and on ``PATH``, and a server must
already be running at ``--url``. SPEED-Bench inputs are downloaded and cached
under ``$HF_HOME/llmcompressor/speedbench/`` on first use (or pass
``--input-file`` to use a local JSONL instead).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.metadata
import importlib.util
import json
import logging
import os
import shlex
import subprocess
import sys
import tempfile
from argparse import Namespace
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from urllib.request import urlopen

logger = logging.getLogger("evaluate")

# Commit of NVIDIA-NeMo/Skills whose SPEED-Bench prepare.py is used to build
# the cached JSONL inputs. Pinned so reruns are reproducible.
SPEEDBENCH_PREPARE_COMMIT = "5ac8609a56ac941540b10c92e68d556e6343cd4c"
SPEEDBENCH_PREPARE_URL = (
    f"https://raw.githubusercontent.com/NVIDIA-NeMo/Skills/{SPEEDBENCH_PREPARE_COMMIT}/"
    "nemo_skills/dataset/speed-bench/prepare.py"
)

# Packages recorded in eval_command.txt for reproducibility.
TRACKED_PACKAGES = (
    "llmcompressor",
    "vllm",
    "transformers",
    "torch",
    "compressed-tensors",
)

# Prompt-token upper bounds used to bucket requests in
# acceptance_by_prompt_length.csv. A prompt lands in the bucket whose upper
# bound is the first bound >= its token count; anything larger than the last
# bound gets its own ">N" bucket.
PROMPT_TOKEN_BOUNDS = (8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)

# Short dataset names accepted on the CLI, mapped to their AIPerf dataset
# names. Anything not listed here is passed through with dashes converted to
# underscores.
ALIASES = {
    name: f"spec_al_{name}"
    for name in ("gsm8k", "math500", "humaneval", "mbpp", "mtbench")
}
ALIASES["qualitative"] = "speed_bench_qualitative"

# Defaults applied to every mode. A value of None means the flag takes no
# argument. Defaults are skipped when the user supplies the same flag
# themselves (see run_profile).
COMMON_DEFAULTS: dict[str, str | None] = {
    "--endpoint-type": "chat",
    "--dataset-sampling-strategy": "sequential",
    "--use-server-token-count": None,
    "--export-level": "raw",
    "--extra-inputs": (
        '{"temperature":1,"chat_template_kwargs":{"enable_thinking":true},'
        '"max_completion_tokens":32768}'
    ),
}

# Per-mode defaults layered on top of COMMON_DEFAULTS.
MODE_DEFAULTS: dict[str, dict[str, str | None]] = {
    "acceptance": {"--concurrency": "64", "--request-timeout-seconds": "900"},
    "speedup": {
        "--streaming": None,
        "--auto-plot": None,
        "--concurrency": "1,4,8,16,32,64,128",
        "--num-profile-runs": "3",
        "--no-profile-run-disable-warmup-after-first": None,
        "--warmup-duration": "30",
        "--benchmark-duration": "100",
        "--benchmark-grace-period": "0",
    },
}


def atomic_write(path: Path, content: str) -> None:
    """Write *content* to *path* atomically via tempfile + rename."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}_", suffix=".tmp")
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(content)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def pkg_version(name: str) -> str:
    """Return the installed version of *name*, or ``'not installed'``."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def find_repo_root(start: Path) -> Path | None:
    """Walk up from *start* to the nearest directory containing ``.git``."""
    try:
        d = start.resolve()
        if d.is_file():
            d = d.parent
        while d != d.parent:
            if (d / ".git").exists():
                return d
            d = d.parent
    except OSError:
        pass
    return None


def find_package_repo(package_name: str) -> Path | None:
    """Find the git repo root for an installed editable package."""
    try:
        spec = importlib.util.find_spec(package_name)
        if spec and spec.origin:
            return find_repo_root(Path(spec.origin))
    except (ModuleNotFoundError, ValueError):
        pass
    return None


def git_sha(repo_root: Path | None) -> str:
    """Return the HEAD SHA of *repo_root*, or ``'unknown'`` on failure."""
    if repo_root is None:
        return "unknown"
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            cwd=repo_root,
            timeout=5,
            check=False,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def package_versions(
    packages: tuple[str, ...] = TRACKED_PACKAGES,
) -> list[str]:
    """Return ``['# pkg: version', ...]`` header lines for *packages*."""
    return [f"# {p}: {pkg_version(p)}" for p in packages]


def prepare_speedbench(dataset_type: str) -> Path:
    """Cache NVIDIA's prepared SPEED-Bench split; AIPerf filters the rows.

    Downloads the pinned ``prepare.py`` from NVIDIA-NeMo/Skills on first use
    and writes ``<config>.jsonl`` under the HF cache. Subsequent calls reuse
    the cached file.
    """
    config = "qualitative"
    if dataset_type.startswith("speed_bench_throughput_"):
        config = "throughput_" + dataset_type.split("_")[3]
    cache_dir = (
        Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
        / "llmcompressor"
        / "speedbench"
        / SPEEDBENCH_PREPARE_COMMIT
    )
    prepared = cache_dir / f"{config}.jsonl"
    if prepared.is_file():
        return prepared
    cache_dir.mkdir(parents=True, exist_ok=True)
    script = cache_dir / "prepare.py"
    if not script.is_file():
        with urlopen(SPEEDBENCH_PREPARE_URL, timeout=60) as response:  # noqa: S310
            script.write_bytes(response.read())
    with tempfile.TemporaryDirectory(dir=cache_dir) as temporary:
        subprocess.run(  # noqa: S603
            [
                sys.executable,
                str(script),
                "--config",
                config,
                "--output_dir",
                temporary,
            ],
            check=True,
        )
        (Path(temporary) / prepared.name).replace(prepared)
    return prepared


@cache
def conversation_counts(source: Path) -> Counter[str]:
    """Count source conversations per category for native acceptance runs."""
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as handle:
        return Counter(json.loads(line)["category"] for line in handle if line.strip())


def speedbench_args(name: str, args: Namespace) -> list[str]:
    """Prepare SPEED-Bench inputs and add the default acceptance budget.

    Resolves the SPEED-Bench JSONL (from ``--input-file`` or the cached
    download) and, for acceptance runs without an explicit request budget,
    sets ``--num-conversations`` to cover the whole split.
    """
    source = args.input_file or prepare_speedbench(name)
    arguments = ["--custom-dataset-type", name]
    if args.input_file is None:
        arguments.extend(["--input-file", str(source)])
    if args.mode == "acceptance" and not any(
        (args.request_count, args.num_conversations, args.benchmark_duration)
    ):
        counts = conversation_counts(source.resolve())
        category = name.removeprefix("speed_bench_")
        count = sum(counts.values()) if category == "qualitative" else counts[category]
        if count:
            arguments.extend(["--num-conversations", str(count)])
    return arguments


def save_eval_provenance(output_dir: Path) -> None:
    """Write ``eval_command.txt`` into *output_dir*.

    Records the full command line, timestamp, and package versions so the
    eval can be reproduced.  Best-effort — never blocks the eval on failure.
    """
    try:
        sha = git_sha(find_package_repo("llmcompressor"))
        versions = package_versions()
        header = "\n".join(
            [
                f"# Timestamp: {datetime.now(UTC).isoformat()}",
                f"# Git SHA: {sha}",
                *versions,
            ]
        )
        atomic_write(
            output_dir / "eval_command.txt",
            f"{header}\n{shlex.join(sys.argv)}\n",
        )
    except OSError:
        logger.warning("Failed to save eval_command.txt", exc_info=True)


def acceptance_row(metrics: list[dict | None]) -> dict:
    """Use pooled histograms for acceptance length and per-position rates.

    *metrics* is a list of per-request ``spec_decode_acceptance`` records
    (or ``None`` for failed requests, which are counted in the request totals
    but contribute no accepted tokens). Returns a dict with
    ``acceptance_length`` (1 + mean accepted tokens per step), overall
    ``acceptance_rate_pct`` over draft tokens, and one
    ``acceptance_rate_pos_<n>_pct`` per draft position.
    """
    histogram: Counter[int] = Counter()
    drafts = positions = 0
    for spec in metrics:
        if not spec:
            continue
        histogram.update({int(k): n for k, n in spec["acceptance_histogram"].items()})
        drafts += spec["num_draft_tokens"]
        positions = max(positions, spec.get("num_spec_tokens") or 0)
    steps = sum(histogram.values())
    accepted = sum(k * count for k, count in histogram.items())

    row = {
        "acceptance_length": round(1 + accepted / steps, 4) if steps else "",
        "acceptance_rate_pct": round(100 * accepted / drafts, 2) if drafts else "",
    }
    for position in range(1, max(positions, max(histogram, default=0)) + 1):
        accepted_steps = sum(count for k, count in histogram.items() if k >= position)
        row[f"acceptance_rate_pos_{position}_pct"] = (
            round(100 * accepted_steps / steps, 2) if steps else ""
        )
    return row


def prompt_bin(tokens: int | None) -> str:
    """Bucket a prompt length into one of the ``PROMPT_TOKEN_BOUNDS`` ranges."""
    if tokens is None:
        return "unknown"
    index = bisect_left(PROMPT_TOKEN_BOUNDS, tokens)
    if index == len(PROMPT_TOKEN_BOUNDS):
        return f">{PROMPT_TOKEN_BOUNDS[-1]}"
    low = PROMPT_TOKEN_BOUNDS[index - 1] + 1 if index else 0
    return f"{low}-{PROMPT_TOKEN_BOUNDS[index]}"


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write *rows* to *path* as CSV, unioning keys across rows for columns."""
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def summarize_acceptance_run(
    report: dict, path: Path, root: Path
) -> tuple[list[dict], list[dict], bool]:
    """Calculate one overall row and one row per prompt-length bucket.

    Reads the ``profile_export.jsonl`` sitting next to *path*, keeping only
    ``profiling``-phase records and bucketing them by prompt length. Returns
    ``(overall_rows, by_length_rows, valid)`` where *valid* is False if any
    record failed to parse or the export under-reports vs the summary report.
    """
    metrics = []
    buckets = defaultdict(list)
    valid = True
    with path.with_name("profile_export.jsonl").open() as handle:
        for line in handle:
            try:
                record = json.loads(line)
                if record["metadata"]["benchmark_phase"] != "profiling":
                    continue
                failed = bool(record.get("error"))
                token_metric = "error_isl" if failed else "input_sequence_length"
                tokens = record["metrics"].get(token_metric, {}).get("value")
                bucket = prompt_bin(tokens)
                spec = None if failed else record.get("spec_decode_acceptance")
                metrics.append(spec)
                buckets[bucket].append(spec)
            except (ValueError, KeyError, TypeError) as exc:
                logger.error("%s: %s", path, exc)
                valid = False

    count = report["request_count"]["avg"]
    if (
        sum(bool(spec) for spec in metrics) != count
        or report.get("spec_decode_acceptance_length", {}).get("count", 0) != count
    ):
        logger.error("%s: missing metrics or incomplete request export", path)
        valid = False
    if not metrics:
        return [], [], False

    name = path.parent.relative_to(root).as_posix()
    overall = [{"dataset": name, **acceptance_row(metrics)}]
    by_length = [
        {
            "dataset": name,
            "prompt_length": bucket,
            "requests": len(group),
            **acceptance_row(group),
        }
        for bucket, group in buckets.items()
    ]
    return overall, by_length, valid


def summarize_output_directory(output_dir: Path, mode: str) -> bool:
    """Validate native runs and write the two additional acceptance CSVs.

    Scans *output_dir* for ``profile_export_aiperf.json`` reports (skipping
    ``phases/`` subdirectories), checks each for completeness and request
    errors, and — for acceptance runs — recomputes acceptance metrics into
    ``acceptance.csv`` and ``acceptance_by_prompt_length.csv``. Returns True
    only if every report is present, complete, and error-free.
    """
    paths = [
        path
        for path in sorted(output_dir.rglob("profile_export_aiperf.json"))
        if "phases" not in path.relative_to(output_dir).parts
    ]
    if not paths:
        logger.error("No AIPerf summaries found in %s", output_dir)
    valid = bool(paths)
    overall_rows = []
    length_rows = []
    for path in paths:
        try:
            report = json.loads(path.read_text())
            count = report["request_count"]["avg"]
            errors = report.get("error_request_count", {}).get("avg", 0)
            complete = report["is_complete"] and not report["was_cancelled"]
            if not complete or count <= 0 or errors:
                logger.error("%s: incomplete run or %s request errors", path, errors)
                valid = False
            if mode == "acceptance":
                overall, by_length, records_valid = summarize_acceptance_run(
                    report, path, output_dir
                )
                overall_rows.extend(overall)
                length_rows.extend(by_length)
                valid = valid and records_valid
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.error("%s: %s", path, exc)
            valid = False
    write_csv(output_dir / "acceptance.csv", overall_rows)
    write_csv(output_dir / "acceptance_by_prompt_length.csv", length_rows)
    return valid


def dataset_args(name: str, args: argparse.Namespace) -> list[str]:
    """Resolve dataset aliases and dispatch to the appropriate loader.

    SPEED-Bench datasets are prepared locally and passed as custom datasets;
    everything else becomes ``--public-dataset <name>``.
    """
    name = ALIASES.get(name, name).replace("-", "_")
    if name.startswith("speed_bench_"):
        return speedbench_args(name, args)
    return ["--public-dataset", name]


def run_profile(args: argparse.Namespace, profile_args: list[str], output: Path) -> int:
    """Run AIPerf with preset defaults and explicit CLI overrides.

    Any default flag the user did not supply (matched by canonical long name,
    ignoring ``--no-`` prefixes) is appended. Writes the exact command to
    ``aiperf_command.txt`` in *output* and returns AIPerf's exit code.
    """
    supplied = {arg.split("=", 1)[0].replace("--no-", "--", 1) for arg in profile_args}
    defaults = COMMON_DEFAULTS | MODE_DEFAULTS[args.mode]
    if args.num_profile_runs == 1:
        defaults.pop("--no-profile-run-disable-warmup-after-first", None)
    command = ["aiperf", "profile", *profile_args]
    for flag, value in defaults.items():
        if flag.replace("--no-", "--", 1) not in supplied:
            command.append(flag)
            if value is not None:
                command.append(value)
    command.extend(["--output-artifact-dir", str(output)])
    (output / "aiperf_command.txt").write_text(shlex.join(command) + "\n")
    return subprocess.run(command, check=False).returncode  # noqa: S603


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; see the module docstring for usage."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Other flags pass to 'aiperf profile'. Use canonical long names.",
    )
    parser.add_argument("mode", choices=(*MODE_DEFAULTS, "summarize"))
    parser.add_argument("--output-artifact-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        nargs="+",
        help=(
            "Datasets to run sequentially (default: qualitative for acceptance, "
            "humaneval for speedup)."
        ),
    )
    args, profile_args = parser.parse_known_args(argv)
    if args.mode == "summarize":
        return int(
            not summarize_output_directory(args.output_artifact_dir, "acceptance")
        )
    native_only = {"--config", "-f", "--conversation-num", "--num-sessions"}
    if any(arg.split("=", 1)[0] in native_only for arg in profile_args):
        parser.error("Use canonical flags here; run 'aiperf profile' for YAML.")
    # Inspect the options we need without changing the forwarded arguments.
    profile_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    profile_parser.add_argument("--input-file", type=Path)
    profile_parser.add_argument("--request-count", type=int)
    profile_parser.add_argument("--num-conversations", type=int)
    profile_parser.add_argument("--benchmark-duration", type=float)
    profile_parser.add_argument("--num-profile-runs", type=int)
    args, _ = profile_parser.parse_known_args(profile_args, namespace=args)
    default_dataset = "qualitative" if args.mode == "acceptance" else "humaneval"
    datasets = list(dict.fromkeys(args.dataset or [default_dataset]))
    args.output_artifact_dir.mkdir(parents=True, exist_ok=False)
    save_eval_provenance(args.output_artifact_dir)
    exit_code = 0
    for dataset in datasets:
        output = args.output_artifact_dir / dataset
        output.mkdir()
        run_args = [*profile_args, *dataset_args(dataset, args)]
        returncode = run_profile(args, run_args, output)
        exit_code = exit_code or returncode
    valid = summarize_output_directory(args.output_artifact_dir, args.mode)
    return exit_code or int(not valid)


if __name__ == "__main__":
    sys.exit(main())
