from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.testing_utils import requires_compute_capability, torchrun


def test_requires_compute_capability_skips_non_cuda_accelerator():
    """CUDA SM requirements must skip cleanly on XPU-style backends."""
    with (
        patch("torch.accelerator.is_available", return_value=True),
        patch(
            "torch.accelerator.current_accelerator",
            return_value=SimpleNamespace(type="xpu"),
        ),
    ):
        marker = requires_compute_capability(9, 0)

    assert marker.mark.name == "skip"
    assert marker.mark.kwargs["reason"] == (
        "CUDA compute capability required, found xpu"
    )


@pytest.mark.parametrize(
    "current_test",
    [None, "tests/example.py::TestFeature::test_feature[value (one)] (call)"],
)
def test_torchrun_launches_only_current_test(monkeypatch, tmp_path, current_test):
    monkeypatch.delenv("TORCHELASTIC_RUN_ID", raising=False)
    if current_test is None:
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        expected = f"{__file__}::distributed_test"
    else:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", current_test)
        expected = current_test.removesuffix(" (call)")

    @torchrun(world_size=2)
    def distributed_test():
        pytest.fail("The parent process should launch torchrun, not run the test")

    with (
        patch("subprocess.run", return_value=SimpleNamespace(returncode=0)) as run,
        patch("tempfile.mkdtemp", return_value=str(tmp_path)),
    ):
        distributed_test()

    run.assert_called_once()
    command = run.call_args.args[0]
    assert command[command.index("pytest") + 1] == expected
