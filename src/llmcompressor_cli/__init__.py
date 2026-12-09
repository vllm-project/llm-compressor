# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The ``llmcompressor`` command-line front-end.

This package exists only to be a front-end. **Nothing inside the library may
import it**: the dependency points out of ``llmcompressor``, never into it, so
the installed console script names ``llmcompressor_cli.main:main`` and no
library module is pinned by it.

**Why a sibling package and not ``llmcompressor.cli``.** It ships in the same
distribution -- one wheel, nothing extra to install -- but importing a
*subpackage* executes ``llmcompressor/__init__.py``, which imports the
entrypoints and with them ``datasets`` and the rest of the library. As a
sibling, no verb depends on that: ``--help`` and ``--version`` start in
milliseconds, and ``validate``, ``report`` and ``schemes`` keep working where
the ``llmcompressor`` package or ``datasets`` does not import.

``validate`` and ``report`` do not need ``compressed-tensors`` either, nor
therefore torch or transformers, which it imports. They read shard headers
and quantization parameters in pure Python. Where compressed-tensors does not
import, they match names with a local copy of ``match_name``'s dialect, saying
so, and ``validate`` skips, and counts as skipped, the checks that call into
compressed-tensors itself (its config parser, its compressors' required
tensors and the sample decompression).
``schemes`` reads the preset table out of compressed-tensors and exits 1
without it. ``report`` imports ``llmcompressor`` only to show
``DEFAULT_IGNORE`` membership, and reports that membership as unknown when the
import fails.

Submodules are imported lazily by the verbs, so that ``--help`` stays fast and
a verb needing an optional dependency cannot stop the others from starting.
"""

__all__ = ["main"]

# Bound eagerly, so ``llmcompressor_cli.main`` is the function even after the
# ``main`` submodule has been imported. The submodule imports only argparse
# and the renderer; the verbs import their dependencies when they run.
from .main import main  # noqa: E402
