"""Random kernels. Both interpreters have to agree on every tile, in every order of the threads, without a race."""

import importlib.util

import numpy as np
import pytest
from helpers import floats, ints
from kernels import write_kernel

import tiny_triton as triton


def load_kernel(text, tmp_path):
    path = tmp_path / "fuzz.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location("fuzz", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fuzz


def arguments(n=500):
    """Quarters of small whole numbers: sums of them have no rounding, so an ordering bug can't hide in a tolerance."""
    out = dict(out_ptr=np.zeros(200_000, np.float32), iout_ptr=np.zeros(200_000, np.int32))
    x = np.round(floats(n) * 8) / 4
    return dict(x_ptr=x, i_ptr=ints(n, high=20), **out, n=n, scale=0.5)


@pytest.mark.parametrize("seed", range(80))
def test_random_kernel(seed, tmp_path):
    text = write_kernel(seed)
    kernel = load_kernel(text, tmp_path)
    try:
        report = triton.check(kernel, (2,), arguments(), num_warps=[1, 2, 4][seed % 3])
    except triton.CompileError as error:
        assert "bytes of shared memory" in str(error), text
        pytest.skip("needs more than 48 KB of shared memory")
    assert not report.failed, f"{text}\n{report}"
