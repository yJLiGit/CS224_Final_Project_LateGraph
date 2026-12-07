"""Common pytest setup: each test begins from the same global PyTorch state, so a test that changes the thread count
or the default dtype cannot alter the rounding of the tests that follow it."""
import pytest
import torch


def pytest_configure(config):
    """Silence one deprecation warning PyTorch emits when PyG is imported (it does not concern this repository's
    code)."""
    config.addinivalue_line("filterwarnings", "ignore:`torch.jit.script` is deprecated:FutureWarning")


@pytest.fixture(autouse=True)
def restore_torch_global_state():
    """Put PyTorch's thread count and default dtype back after each test."""
    threads, dtype = torch.get_num_threads(), torch.get_default_dtype()
    yield
    torch.set_num_threads(threads)
    torch.set_default_dtype(dtype)
