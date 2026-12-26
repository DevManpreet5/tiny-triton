"""Closes gaps that a mutation test showed: random small changes to the package that no other test noticed."""

import numpy as np
import pytest
from test_fuzz import load_kernel
from test_ptx import compare
from test_review import kernel, zeros

import tiny_triton as triton

MATH = """
o = tl.program_id(0) * 256 + tl.arange(0, 256)
x = tl.load(x_ptr + o)
tl.store(y_ptr + o, tl.{}(x))
"""
RANGES = {  # values that cover what each function can take
    "exp": np.linspace(-90, 88.7, 4096),
    "log": np.concatenate([np.geomspace(1e-37, 1e38, 4000), np.linspace(1.1, 1.2, 96)]),
    "sqrt": np.geomspace(1e-37, 1e38, 4096),
    "abs": np.linspace(-1e30, 1e30, 4096),
}


@pytest.mark.parametrize("start,num_warps", [(256, 1), (32, 1), (64, 4), (1024, 2)])
def test_arange_that_does_not_start_at_zero(start, num_warps, tmp_path):
    body = f"o = tl.arange({start}, {start * 2})\ntl.store(y_ptr + (o - {start}), o * 1.0)"
    run, want = kernel("y_ptr", body, tmp_path), np.arange(start, start * 2, dtype=np.float32)
    report = triton.check(run, 1, dict(y_ptr=zeros(start)), num_warps, expected=dict(y_ptr=want))
    assert not report.failed, report
    assert compare(run, 1, dict(y_ptr=zeros(start)), num_warps) == []


@pytest.mark.parametrize("num_warps", [1, 2, 4, 8, 16, 32])
def test_every_number_of_warps(num_warps, tmp_path):
    run = kernel("x, out", "tl.store(out, tl.sum(tl.load(x + tl.arange(0, 2048))))", tmp_path)
    args = dict(x=np.arange(2048, dtype=np.float32), out=zeros(1))
    assert not triton.check(run, 1, args, num_warps, expected=dict(out=zeros(1) + 2047 * 1024)).failed


def test_an_int_that_is_off_by_one(tmp_path):
    run = kernel("out", "o = tl.arange(0, 4)\ntl.store(out + o, o * 1000000 + 1)", tmp_path)
    want = np.arange(4, dtype=np.int32) * 1000000
    assert not triton.check(run, 1, dict(out=want * 0), expected=dict(out=want + 1)).failed
    assert triton.check(run, 1, dict(out=want * 0), expected=dict(out=want)).failed == ["output"]


@pytest.mark.parametrize("cell", [4 + 8191, 4 + 8192, -8192, -8193])
def test_the_first_cells_behind_the_guards(cell, tmp_path):
    run = kernel("out", f"o = tl.arange(0, 4)\ntl.store(out + o, 1.0)\ntl.store(out + {cell}, 2.0)", tmp_path)
    assert "guards" in triton.check(run, 1, dict(out=zeros())).failed


def test_three_axes_are_too_many(tmp_path):
    with pytest.raises(triton.CompileError, match="at most two axes"):
        triton.check(kernel("out", "y = tl.arange(0, 4)[:, None, None]", tmp_path), 1, dict(out=zeros()))


def math_case(name, tmp_path):
    x = RANGES[name].astype(np.float32)
    run = load_kernel(
        "import tiny_triton as triton\nimport tiny_triton.language as tl\n\n\n@triton.jit\ndef fuzz(x_ptr, y_ptr):\n"
        + "".join(f"    {line}\n" for line in MATH.format(name).strip().split("\n")), tmp_path
    )  # fmt: skip
    with np.errstate(over="ignore"):
        want = getattr(np, name)(x.astype(np.float64)).astype(np.float32)
    return dict(kernel=run, grid=(16,), args=dict(x_ptr=x, y_ptr=np.zeros_like(x)), expected=dict(y_ptr=want))


@pytest.mark.parametrize("name", RANGES)
def test_math_functions(name, tmp_path):
    case = math_case(name, tmp_path)
    report = triton.check(**case)
    assert not report.failed, report


@pytest.mark.parametrize("name", RANGES)
def test_math_functions_as_ptx(name, tmp_path):
    """The log in PTX goes over log2, so it may be a rounding step away from the one in the interpreter."""
    case = math_case(name, tmp_path)
    assert compare(**case, exact=name != "log") == []


@pytest.mark.gpu
@pytest.mark.parametrize("name", RANGES)
def test_math_functions_on_the_gpu(name, tmp_path, record_property):
    case = math_case(name, tmp_path)
    case["kernel"][case["grid"]](**case["args"])
    got, want = case["args"]["y_ptr"].astype(np.float64), case["expected"]["y_ptr"].astype(np.float64)
    use = np.abs(want) > 1.2e-38  # below that there are not enough bits for a relative error
    record_property("largest_relative_error", float(np.max(np.abs(got[use] / want[use] - 1))))
    assert not triton.check(**case, gpu=True).failed


def test_cdiv():
    assert [triton.cdiv(n, 4) for n in (1, 4, 5, 8, 9)] == [1, 1, 2, 2, 3]


SMALL = {  # body -> what the four cells of `out` should hold. x is 0, 1, 2, 3
    "for i in range(2, 4):\n    v = v + i\ntl.store(out + o, v)": [5, 6, 7, 8],
    "for i in range(1, 6, 2):\n    v = v + i\ntl.store(out + o, v)": [9, 10, 11, 12],
    "tl.store(out + o, tl.sum(v[:, None] + v[None, :], axis=-1))": [6, 10, 14, 18],
    "tl.store(out + o, tl.max(v[:, None] - v[None, :], axis=-2))": [3, 2, 1, 0],
    "tl.store(out + o, tl.log(v - 1.0))": [np.nan, -np.inf, 0, np.log(2)],
    "tl.store(out + o, tl.sqrt(1.0 - v))": [1, 0, np.nan, np.nan],
    "tl.store(out + o, (v - 1.0) / 0.0)": [-np.inf, np.nan, np.inf, np.inf],
    "tl.store(out + o, tl.where(o + -2147483648 < 0, 1.0, 2.0))": [1, 1, 1, 1],
    "tl.store(out + o, (o + 2147483647) * 1.0)": [2147483647, -2147483648, -2147483647, -2147483646],
    "tl.store(out + o, load(x + o) + arange(0, 4))": [0, 2, 4, 6],
}


@pytest.mark.parametrize("body", SMALL)
def test_small_kernels(body, tmp_path):
    start = "o = tl.arange(0, 4)\nv = tl.load(x + o)\n"
    text = "import tiny_triton as triton\nimport tiny_triton.language as tl\n"
    text += "from tiny_triton.language import arange, load\n\n\n@triton.jit\ndef fuzz(x, out):\n"
    run = load_kernel(text + "".join(f"    {line}\n" for line in (start + body).split("\n")), tmp_path)
    args = dict(x=np.arange(4, dtype=np.float32), out=zeros())
    report = triton.check(run, 1, args, 1, expected=dict(out=np.array(SMALL[body], np.float32)))
    assert not report.failed, report
    assert compare(run, 1, args, 1, exact="log" not in body) == []


@pytest.mark.parametrize("line,message", [
    ("y = -(tl.arange(0, 4) < 2)", "not supported on tiles"), ("y = tl.full((4,), 1.5, tl.int32)", "1.5 is a float"),
    ("y = tl.program_id(3)", "0, 1 or 2"), ("y = tl.sum(tl.arange(0, 4), axis=-2)", "there is no axis"),
])  # fmt: skip
def test_messages_that_nobody_asked_for_before(line, message, tmp_path):
    with pytest.raises(triton.CompileError, match=message):
        triton.check(kernel("out", line, tmp_path), 1, dict(out=zeros()))


def test_all_three_axes_of_a_grid(tmp_path):
    body = "p = tl.program_id(0) + tl.program_id(1) * 2 + tl.program_id(2) * 6\ntl.store(out + p, p)"
    run, args = kernel("out", body, tmp_path), dict(out=zeros(24, np.int32) - 1)
    report = triton.check(run, (2, 3, 4), args, 1, expected=dict(out=np.arange(24)))
    assert not report.failed, report
    assert compare(run, (2, 3, 4), args, 1) == []


def test_explain_cuts_long_lists_only_when_asked(tmp_path):
    run = kernel("x, out", "o = tl.arange(0, 256)\ntl.store(out + o, tl.load(x + o))", tmp_path)
    args = dict(x=zeros(256), out=zeros(256))
    short, full = triton.explain(run, args), triton.explain(run, args, limit=None)
    assert " more" in short and " more" not in full and len(short) < len(full)
    line = short.split("tl.store")[1]
    assert line.count("        ptx  ") == 5  # four lines and "... more"
