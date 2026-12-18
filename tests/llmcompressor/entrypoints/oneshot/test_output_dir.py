from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.distributed as dist

from llmcompressor.entrypoints.oneshot import Oneshot, oneshot
from tests.testing_utils import torchrun


@pytest.mark.parametrize("entrypoint", [Oneshot, oneshot])
@pytest.mark.parametrize("kwargs", [{}, {"output_dir": None}, {"output_dir": ""}])
def test_requires_output_dir_before_loading_model(entrypoint, kwargs, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("model preprocessing ran without an output directory")

    monkeypatch.setattr(
        import_module("llmcompressor.entrypoints.oneshot"), "pre_process", fail
    )
    with pytest.raises(ValueError, match="output_dir"):
        entrypoint(model="unused", recipe=[], **kwargs)


def test_ordinary_save_forwards_options(tmp_path):
    utils = import_module("llmcompressor.entrypoints.utils")
    model = SimpleNamespace(save_pretrained=Mock())
    args = SimpleNamespace(model=model, processor=None, save_compressed=True)

    utils.post_process(
        model_args=args,
        output_dir=str(tmp_path),
        save_pretrained_kwargs={"max_shard_size": "4GB", "save_original_format": False},
    )

    model.save_pretrained.assert_called_once_with(
        str(tmp_path),
        save_compressed=True,
        max_shard_size="4GB",
        save_original_format=False,
    )


@pytest.mark.parametrize("source", [False, True])
def test_only_source_saves_processor(tmp_path, monkeypatch, source):
    utils = import_module("llmcompressor.entrypoints.utils")
    monkeypatch.setattr(utils, "is_source_process", lambda: source)
    model = SimpleNamespace(save_pretrained=Mock())
    processor = SimpleNamespace(save_pretrained=Mock())
    args = SimpleNamespace(model=model, processor=processor, save_compressed=True)

    utils.post_process(model_args=args, output_dir=str(tmp_path))

    assert processor.save_pretrained.call_count == int(source)


@torchrun(world_size=2)
def test_distributed_only_source_saves_processor(tmp_path):
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    utils = import_module("llmcompressor.entrypoints.utils")
    model = SimpleNamespace(save_pretrained=Mock())
    processor = SimpleNamespace(save_pretrained=Mock())
    args = SimpleNamespace(model=model, processor=processor, save_compressed=True)

    utils.post_process(model_args=args, output_dir=str(tmp_path))

    assert processor.save_pretrained.call_count == int(dist.get_rank() == 0)
