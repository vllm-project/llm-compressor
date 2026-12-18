# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy

import pytest

from llmcompressor.entrypoints.utils import post_process
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter


@pytest.fixture
def async_writers(monkeypatch):
    writers = []
    initialize = AsyncWriter.__init__

    def track(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        writers.append(self)

    monkeypatch.setattr(AsyncWriter, "__init__", track)
    return writers


@pytest.fixture
def save_after_apply():
    """Run ordinary post-processing without saving a test-only processor."""

    def save(run, output_dir=None):
        model_args = copy(run.model_args)
        model_args.processor = None
        post_process(
            model_args=model_args,
            recipe_args=run.recipe_args,
            output_dir=output_dir or run.output_dir,
        )

    return save


@pytest.fixture
def streamed_tensors(monkeypatch):
    """Capture expected checkpoint values before terminal saving consumes them."""
    tensors = {}
    save = AsyncWriter.save

    def capture(self, module_name, module):
        if self.is_source:
            state = {}
            prefix = f"{module_name}." if module_name else ""
            module._save_to_state_dict(state, prefix, keep_vars=False)
            tensors.update(
                {name: tensor.detach().cpu().clone() for name, tensor in state.items()}
            )
        return save(self, module_name, module)

    monkeypatch.setattr(AsyncWriter, "save", capture)
    return tensors
