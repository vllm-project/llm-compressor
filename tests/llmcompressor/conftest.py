import gc
import os
import shutil
import tempfile
from typing import List

import pytest

from llmcompressor.modifiers.factory import ModifierFactory

os.environ["NM_TEST_MODE"] = "True"
os.environ["NM_TEST_LOG_DIR"] = "nm_temp_test_logs"


@pytest.fixture(autouse=True)
def _release_accelerator_memory_between_tests():
    """Break reference cycles left by finished tests before the next one starts.

    ``offload_module`` replaces ``forward`` with a bound method whose closure
    captures the module, so passing tests keep their tensors alive until the
    cyclic garbage collector runs. That retained memory makes later CUDA tests
    OOM (or makes compressed_tensors' memory scheduler think nothing fits).
    ``gc.collect(1)`` frees the cycles in ~0.4 ms; the allocator reuses the
    reserved blocks, so there is no need to call ``empty_cache()``.
    """
    yield
    gc.collect(1)


@pytest.fixture
def setup_modifier_factory():
    ModifierFactory.refresh()
    assert ModifierFactory._loaded, "ModifierFactory not loaded"


def _get_files(
    directory: str, ignore_dirs: List[str] = [], ignore_files: List[str] = []
) -> List[str]:
    list_filepaths = []
    ignore_dirs = tuple(ignore_dirs)  # has to be a tuple for str.startswith
    ignore_files = tuple(ignore_files)  # has to be a tuple for str.startswith
    for root, dirs, files in os.walk(directory):
        dirs[:] = [dir_ for dir_ in dirs if not str(dir_).startswith(ignore_dirs)]
        for file in files:
            if ignore_files and file.startswith(ignore_files):
                continue
            list_filepaths.append(os.path.join(os.path.abspath(root), file))
    return list_filepaths


def _files_size_mb(path_list: List[str]) -> int:
    files_size = 0
    for file_path in path_list:
        try:
            files_size += os.path.getsize(file_path)
        # if file is deleted between the time we get the list of files
        # and the time we get the size of the file, ignore it
        except FileNotFoundError:
            pass

    return files_size / 1024 / 1024


@pytest.fixture(scope="session", autouse=True)
def check_for_created_files():
    local_ignore_dirs = ["__pycache__", "sparse_logs", "test-results", ".pytest_cache"]
    local_ignore_files = [".coverage"]
    tmp_ignore_dirs = ["pytest-of", "torchinductor", "torchrun-logs"]
    start_files_root = _get_files(
        directory=r".", ignore_dirs=local_ignore_dirs, ignore_files=local_ignore_files
    )
    start_files_temp = _get_files(
        directory=tempfile.gettempdir(), ignore_dirs=tmp_ignore_dirs
    )
    yield
    log_dir = os.environ.get("NM_TEST_LOG_DIR")
    if os.path.isdir(log_dir):
        shutil.rmtree(log_dir)

    # allow creation of __pycache__ directories
    end_files_root = _get_files(
        directory=r".", ignore_dirs=local_ignore_dirs, ignore_files=local_ignore_files
    )
    # assert no files created in root directory while running
    # the pytest suite
    assert len(start_files_root) >= len(end_files_root), (
        f"{len(end_files_root) - len(start_files_root)} "
        f"files created in current working "
        f"directory during pytest run. "
        f"Created files: {set(end_files_root) - set(start_files_root)}"
    )

    max_allowed_sized_temp_files_megabytes = 1
    # pytest temp files are automatically deleted, exclude from size calculation
    end_files_temp = _get_files(
        directory=tempfile.gettempdir(), ignore_dirs=tmp_ignore_dirs
    )
    created_temp_files = set(end_files_temp) - set(start_files_temp)

    # assert no more than 1 megabyte of temp files created in temp directory
    # while running the pytest suite (excluding files created by pytest)
    size_of_temp_files_megabytes = _files_size_mb(created_temp_files)
    assert max_allowed_sized_temp_files_megabytes >= size_of_temp_files_megabytes, (
        f"{size_of_temp_files_megabytes} "
        f"megabytes of temp files created in temp directory during pytest run. "
        f"Created files: {set(end_files_temp) - set(start_files_temp)}"
    )


@pytest.fixture(autouse=True, scope="function")
def setup_fresh_session():
    """
    setup any state tied to the execution of the given method in a
    class.  setup_method is invoked for every test method of a class.
    """
    from llmcompressor.core import reset_session

    # start with a clean session for each test
    reset_session()
    yield
    # reset the session after each test
    reset_session()
