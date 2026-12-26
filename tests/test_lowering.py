"""Cases that the examples and the random kernels do not reach."""

import numpy as np
import pytest
from helpers import floats
from test_fuzz import load_kernel

import tiny_triton as triton

HEAD = """import tiny_triton as triton
import tiny_triton.language as tl


@triton.jit
def fuzz(x_ptr, y_ptr, n):
"""


def check(body, tmp_path, num_warps=4, y=1024, grid=(1,), **options):
    lines = "".join(f"    {line}\n" for line in body.strip("\n").split("\n"))
    kernel = load_kernel(HEAD + lines, tmp_path)
    args = dict(x_ptr=floats(1024), y_ptr=np.zeros(y, np.float32), n=1000)
    kinds, _, _ = kernel.bind((), args)
    return triton.check(kernel, grid, args, num_warps, **options), kernel.compile(kinds, num_warps).thread


def test_a_small_tile_is_read_by_few_threads_first_and_by_all_later(tmp_path):
    """64 elements keep half of the 128 threads idle. What those threads skipped must not be reused afterwards."""
    body = """
one = tl.load(x_ptr + tl.arange(0, 1))
small = tl.load(x_ptr + tl.arange(0, 64)) + one
large = tl.load(x_ptr + tl.arange(0, 256)) + one
tl.store(y_ptr + tl.arange(0, 64), small)
tl.store(y_ptr + 64 + tl.arange(0, 256), large)
"""
    report, _ = check(body, tmp_path)
    assert not report.failed, report


@pytest.mark.parametrize("rows,columns", [(4, 16), (16, 4), (1, 64), (64, 1), (8, 128), (2, 256), (128, 8)])
@pytest.mark.parametrize("axis", [0, 1, None])
def test_reductions_of_every_shape(rows, columns, axis, tmp_path):
    size = {0: columns, 1: rows, None: 1}[axis]
    place = "y_ptr" if axis is None else f"y_ptr + tl.arange(0, {size})"
    body = f"""
x = tl.load(x_ptr + tl.arange(0, {rows})[:, None] * {columns} + tl.arange(0, {columns})[None, :])
tl.store({place}, tl.sum(x, axis={axis}))
"""
    report, _ = check(body, tmp_path)
    assert not report.failed, report


def test_work_on_whole_tiles_needs_no_shared_memory(tmp_path):
    body = """
offs = tl.arange(0, 256)
x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
tl.store(y_ptr + offs, tl.where(x > 0, tl.sqrt(tl.abs(x)), x * offs))
"""
    report, thread = check(body, tmp_path)
    assert not report.failed, report
    assert (thread.attrs["shared"], thread.attrs["barriers"]) == (0, 0)


def test_a_mask_can_be_broadcast_from_loaded_values(tmp_path):
    body = """
x = tl.load(x_ptr + tl.arange(0, 16))
positive = (x > 0)[:, None]
offs = tl.arange(0, 16)[:, None] * 32 + tl.arange(0, 32)[None, :]
tl.store(y_ptr + offs, 1.0, mask=positive & (offs < n))
"""
    report, _ = check(body, tmp_path)
    assert not report.failed, report


def test_two_values_that_swap_in_a_loop(tmp_path):
    body = """
offs = tl.arange(0, 32)
a = tl.load(x_ptr + offs)
b = tl.load(x_ptr + 32 + offs)
for i in range(3):
    c = a
    a = b
    b = c
tl.store(y_ptr + offs, a)
tl.store(y_ptr + 32 + offs, b)
"""
    x = floats(1024)
    want = np.zeros(1024, np.float32)
    want[:32], want[32:64] = x[32:64], x[:32]
    report, _ = check(body, tmp_path, y=64, expected=dict(y_ptr=want[:64]))
    assert not report.failed, report


def test_a_loop_that_never_runs(tmp_path):
    body = """
offs = tl.arange(0, 64)
x = tl.load(x_ptr + offs)
total = tl.zeros((64,), tl.float32)
for i in range(n, 10):
    total += x * tl.sum(x)
tl.store(y_ptr + offs, total + tl.max(x))
"""
    report, _ = check(body, tmp_path)
    assert not report.failed, report


def test_the_barrier_at_the_end_of_a_loop_is_only_there_when_needed(tmp_path):
    """The trap. With one reduction in the loop, the next round's writes can overtake this round's reads. With two,
    the barrier of the other one is already in between."""
    start = "x = tl.load(x_ptr + tl.arange(0, 128))\ntotal = 0.0\nfor i in range(3):\n"
    end = "\ntl.store(y_ptr, total)"
    one = start + "    total += tl.sum(x + total)" + end
    two = start + "    total += tl.sum(x + total)\n    total += tl.max(x - total)" + end
    for body, barriers in ((one, 2), (two, 2)):
        report, thread = check(body, tmp_path)
        assert not report.failed, report
        assert thread.attrs["barriers"] == barriers
        for number in range(barriers):
            assert "races" in check(body, tmp_path, drop=number)[0].failed


def test_the_same_kernel_always_gives_the_same_ptx(tmp_path):
    from helpers import example

    from tiny_triton.ptx import Ptx

    texts = set()
    for _ in range(3):
        case = example("matmul").case()
        texts.add(Ptx(case["kernel"].compile(case["kernel"].bind((), case["args"])[0]).thread).text())
    assert len(texts) == 1


def test_a_masked_load_without_other_is_undefined(tmp_path):
    body = """
offs = tl.arange(0, 32)
x = tl.load(x_ptr + offs, mask=offs < 16)
tl.store(y_ptr + offs, x)
"""
    want = np.zeros(1024, np.float32)
    want[:16] = floats(1024)[:16]
    report, _ = check(body, tmp_path, y=32, expected=dict(y_ptr=want[:32]))
    assert report.failed == ["output"] and "is nan" in str(report)
