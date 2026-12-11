# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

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
