"""Anything unsupported has to stop with the source line and a sentence that helps."""

import importlib.util

import numpy as np
import pytest

import tiny_triton as triton

HEAD = """import tiny_triton as triton
import tiny_triton.language as tl

SIZE = 64


@triton.jit
def kernel(x_ptr, i_ptr, n, N: tl.constexpr):
    offs = tl.arange(0, 64)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
"""

CASES = {
    "y = tl.sigmoid(x)": "tl.sigmoid is not supported",
    "y = x.sum()": "Use the tl functions, not methods",
    "y = tl.arange(0, 100)": "must be powers of two",
    "y = tl.arange(0, n)": "must be constexpr ints",
    "y = tl.zeros((3, 4), tl.float32)": "sizes that are powers of two",
    "y = tl.arange(0, SIZE)": "`SIZE` is a global",
    "y = unknown + 1": "`unknown` is not known here",
    "if n > 3:\n        pass": "`if` needs a constexpr",
    "while n > 3:\n        pass": "`while` is not supported",
    "y = x // 2": "only supported on constexpr values",
    "y = x + tl.arange(0, 32)": "shapes don't fit together",
    "y = tl.exp(offs)": "tl.exp needs floats",
    "y = x & x": "works on masks and ints",
    "y = x and x": "Write (a) & (b)",
    "y = 0 < x < 1": "at a time",
    "y = x[0]": "to add an axis",
    "y = x_ptr - 1": "`array + int offset`",
    "y = x_ptr + x": "`array + int offset`",
    "tl.store(x, x)": "must be a pointer",
    "tl.store(x_ptr, x)": "single address",
    "tl.store(i_ptr + offs, x)": "This array holds int32",
    "tl.store(x_ptr + offs, x, mask=x)": "A mask is a comparison",
    "y = tl.load(x_ptr + offs, other=0.0)": "`other=` needs a `mask=`",
    "y = tl.load(x_ptr + offs, cache='wb')": "does not support `cache`",
    "y = tl.load()": "tl.load needs pointer",
    "y = tl.sum(x, axis=1)": "there is no axis 1",
    "y = tl.sum(x > 0)": "needs a tile of floats or ints",
    "y = tl.dot(x, x)": "tl.dot needs tiles of shape",
    "y = tl.dot(x[:, None], x[None, :])": "K >= 16",
    "y = tl.where(x, 1.0, 0.0)": "must be a comparison",
    "y = (x > 0) + 1": "does not work on i1",
    "return x": "can't return a value",
    "if N > 3:\n        return\n    y = 1": "return early",
    "a, b = 1, 2": "Assign one name at a time",
    "for i in range(3):\n        y = i\n    z = y": "first set inside a loop",
    "total = 0\n    for i in range(3):\n        total += tl.sum(x)": "`total` starts the loop as i32",
    "for i in range(0, n, n):\n        pass": "step of range must be a positive constexpr",
    "for i in range(0, N, 0):\n        pass": "step of range must be a positive constexpr",
    "for i in x:\n        pass": "Only `for name in range",
    "y = 1 / 0": "Can't work out `1 / 0`",
    "y = N + 'a'": "Can't work out",
    "y = max(n, 3)": "only works on constexpr values",
    "import os": "`import` is not supported",
    "y = [i for i in range(3)]": "is not supported inside a kernel",
    "y = triton.cdiv(n, 2)": "Use the tl functions, not methods",
}


def compile_kernel(body, tmp_path, x=None, n=10, **options):
    path = tmp_path / "wrong.py"
    path.write_text(HEAD + f"    {body}\n")
    spec = importlib.util.spec_from_file_location("wrong", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    x = np.zeros(64, np.float32) if x is None else x
    return triton.check(module.kernel, (1,), dict(x_ptr=x, i_ptr=np.zeros(64, np.int32), n=n, N=4), **options)


@pytest.mark.parametrize("body", CASES)
def test_message(body, tmp_path):
    with pytest.raises(triton.CompileError) as error:
        compile_kernel(body, tmp_path)
    message = str(error.value)
    assert CASES[body] in message
    assert message.startswith("wrong.py:1")  # the line, followed by its text
    assert any(line.strip() in message for line in body.split("\n"))


def test_arguments(tmp_path):
    with pytest.raises(triton.CompileError, match="holds float64"):
        compile_kernel("pass", tmp_path, x=np.zeros(4))
    with pytest.raises(triton.CompileError, match="does not fit in 32 bits"):
        compile_kernel("pass", tmp_path, n=2**31)
    with pytest.raises(triton.CompileError, match="is a str"):
        compile_kernel("pass", tmp_path, n="10")
    with pytest.raises(triton.CompileError, match="num_warps must be"):
        compile_kernel("pass", tmp_path, num_warps=3)


def test_too_much_shared_memory_names_the_tiles(tmp_path):
    body = """a = tl.load(x_ptr + tl.arange(0, 128)[:, None] * 64 + tl.arange(0, 64)[None, :])
    b = tl.load(x_ptr + tl.arange(0, 64)[:, None] * 128 + tl.arange(0, 128)[None, :])
    c = tl.dot(a, b)"""
    with pytest.raises(triton.CompileError) as error:
        compile_kernel(body, tmp_path)
    assert "65536 bytes of shared memory, but a block has 49152" in str(error.value)
    assert "32768 bytes  a [128, 64], line 11" in str(error.value)
    assert "32768 bytes  b [64, 128], line 12" in str(error.value)


def test_tl_functions_outside_of_a_kernel():
    with pytest.raises(RuntimeError, match="only works inside"):
        triton.language.arange(0, 4)


def test_running_without_a_gpu():
    pytest.importorskip("numpy")
    from helpers import example

    from tiny_triton import runtime

    try:
        runtime.driver()
    except RuntimeError as error:
        assert "works without a GPU" in str(error)
    else:
        pytest.skip("there is a GPU here")
    case = example("vector_add").case()
    with pytest.raises(RuntimeError, match="No NVIDIA driver found"):
        case["kernel"][case["grid"]](**case["args"])
