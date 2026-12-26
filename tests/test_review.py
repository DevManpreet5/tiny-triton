"""Each of these was a real defect once, found by a review that tried to break the project."""

import numpy as np
import pytest
from test_fuzz import load_kernel

import tiny_triton as triton
import tiny_triton.language as tl
from tiny_triton import runtime
from tiny_triton.interp import PYTHON, Memory, run_block

HEAD = """import tiny_triton as triton
import tiny_triton.language as tl


@triton.jit
def fuzz({}):
"""


def kernel(params, body, tmp_path):
    lines = "".join(f"    {line}\n" for line in body.strip("\n").split("\n"))
    return load_kernel(HEAD.format(params) + lines, tmp_path)


def zeros(n=4, dtype=np.float32):
    return np.zeros(n, dtype)


def test_and_or_return_the_operand_and_stop_early(tmp_path):
    body = """
size = C or 3
if C != 0 and 8 // C > 1:
    size = 100
tl.store(out + tl.arange(0, 4), size)
"""
    run = kernel("out, C: tl.constexpr", body, tmp_path)
    for c, want in ((0, 3), (5, 5), (2, 100)):
        report = triton.check(run, 1, dict(out=zeros(), C=c), expected=dict(out=zeros() + want))
        assert not report.failed, report


def test_constexprs_that_are_equal_in_python_get_their_own_kernel(tmp_path):
    run = kernel("x, out, C: tl.constexpr", "o = tl.arange(0, 4)\ntl.store(out + o, tl.load(x + o) * C)", tmp_path)
    x = np.full(4, 2**30, np.int32)
    assert not triton.check(run, 1, dict(x=x // 2**28, out=zeros(), C=4), expected=dict(out=zeros() + 16)).failed
    assert not triton.check(run, 1, dict(x=x, out=zeros(), C=4.0), expected=dict(out=zeros() + 2.0**32)).failed


def test_a_slice_that_adds_no_axis_changes_nothing(tmp_path):
    body = """
o = tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :]
v = tl.load(x + o)
w = v[0:0] if False else v
tl.store(out + o[:, :], v[:, :] + tl.arange(0, 4)[:][None, :])
"""
    body = "\n".join(line for line in body.split("\n") if "0:0" not in line)
    x = np.arange(16, dtype=np.float32)
    want = (x.reshape(4, 4) + np.arange(4)).reshape(-1)
    report = triton.check(kernel("x, out", body, tmp_path), 1, dict(x=x, out=zeros(16)), expected=dict(out=want))
    assert not report.failed, report


@pytest.mark.parametrize("line", [
    "tl.store(out, 3000000000)", "y = tl.arange(0, 4) < 3000000000", "y = tl.arange(0, 4) * 1e39",
    "for i in range(0, 2**40):\n    pass",
])  # fmt: skip
def test_numbers_that_need_more_than_32_bits(line, tmp_path):
    with pytest.raises(triton.CompileError, match="does not fit in 32 bits"):
        triton.check(kernel("out", line, tmp_path), 1, dict(out=zeros(4, np.int32)))


@pytest.mark.parametrize("line", [
    "tl.store(out, (1, 2))", "tl.store(out, 'a')", "tl.store(out, tl.load)", "y = tl.full((4,), None, tl.int32)",
    "y = tl.program_id(0.0)", "n //= 0", "n |= 1.5",
    "j = 5\nfor i in range(2):\n    for j in range(2):\n        pass",
])  # fmt: skip
def test_these_are_compile_errors_and_not_crashes(line, tmp_path):
    with pytest.raises(triton.CompileError, match="fuzz.py:"):
        triton.check(kernel("out, n: tl.constexpr", line, tmp_path), 1, dict(out=zeros(4, np.int32), n=3))


def test_more_operators_with_assignment_on_constexprs(tmp_path):
    run = kernel("out, n: tl.constexpr", "n //= 2\nn **= 2\ntl.store(out + tl.arange(0, 4), n)", tmp_path)
    assert not triton.check(run, 1, dict(out=zeros(), n=7), expected=dict(out=zeros() + 9)).failed


def test_float_literals_have_32_bits(tmp_path):
    body = "o = tl.arange(0, 4)\ntl.store(out + o, tl.where(tl.load(x + o) == 0.1, 1.0, 0.0))"
    args = dict(x=np.full(4, 0.1, np.float32), out=zeros())
    assert not triton.check(kernel("x, out", body, tmp_path), 1, args, expected=dict(out=zeros() + 1)).failed


def test_abs_of_the_smallest_int(tmp_path):
    body = "o = tl.arange(0, 4)\ntl.store(out + o, tl.abs(tl.load(x + o)))"
    args = dict(x=np.full(4, -(2**31), np.int32), out=zeros(4, np.int32))
    assert not triton.check(kernel("x, out", body, tmp_path), 1, args).failed


def test_the_tolerance_does_not_hide_small_values_next_to_a_huge_one(tmp_path):
    body = "o = tl.arange(0, 8)\nv = tl.load(x + o)\ntl.store(out + o, tl.where(v < 100, 0.0, v))"
    x = np.array([1, 2, 50, 90, 1e8, 3, 4, 5], np.float32)
    report = triton.check(kernel("x, out", body, tmp_path), 1, dict(x=x, out=zeros(8)), expected=dict(out=x))
    assert "wrong in 7 of 8 cells" in str(report)


@pytest.mark.parametrize("who", ["pid < 1", "pid > 0"])
def test_a_read_by_the_first_writer_races_with_the_second_one(who, tmp_path):
    body = f"""
pid = tl.program_id(0)
o = tl.arange(0, 4)
v = tl.load(x + o, mask=o * 0 + {who}, other=7.0)
tl.store(out + pid * 4 + o, v)
tl.store(x + o, 0.0)
"""
    report = triton.check(kernel("x, out", body, tmp_path), 2, dict(x=zeros(), out=zeros(8)))
    assert "races" in report.failed, report


@pytest.mark.parametrize("what", ["tl.store(x + 8196 + o, 1.0)", "tl.store(x + o, tl.load(x + 8196 + o))"])
def test_landing_in_another_array_is_outside_too(what, tmp_path):
    """The next array starts 8,192 cells after the end of x."""
    run = kernel("x, y", f"o = tl.arange(0, 4)\n{what}\ntl.store(y + o, 1.0)", tmp_path)
    assert "guards" in triton.check(run, 1, dict(x=zeros(), y=zeros())).failed


def test_one_array_under_two_names(tmp_path):
    body = "o = tl.arange(0, 4)\nv = tl.load(x + o)\ntl.store(y + 3 + o * -1, v)"
    x = np.arange(4, dtype=np.float32)
    assert triton.check(kernel("x, y", body, tmp_path), 1, dict(x=x, y=x)).failed == ["races"]
    assert not triton.check(kernel("x, y", body, tmp_path), 1, dict(x=x, y=x.copy())).failed


def test_guards_far_from_the_first_and_the_last_array():
    memory = Memory(dict(x=zeros(), y=zeros()))
    memory.cells[10] = 0
    memory.cells[-10] = 0
    assert [(name, count) for name, _, count in memory.damaged_guards()] == [("x", 1), ("y", 1)]


def test_a_launch_only_writes_back_what_was_stored(tmp_path, monkeypatch):
    """Without a GPU here, the Block IR takes its place."""

    def instead(compiled, memory, scalars, grid):
        run_block(compiled.block, memory, scalars, grid)

    monkeypatch.setattr(triton, "run_gpu", instead)
    run = kernel("out, x", "o = tl.arange(0, 4)\ntl.store(out + o, tl.load(x + o) + 1)", tmp_path)
    both = zeros()
    run[1](both, both)
    np.testing.assert_array_equal(both, zeros() + 1)
    x, out = zeros(), zeros()
    x.flags.writeable = False
    run[1](out, x)
    np.testing.assert_array_equal(out, zeros() + 1)
    assert runtime.run_gpu is not instead


# Found by the second review.


def test_a_mostly_empty_output_is_still_compared(tmp_path, monkeypatch):
    """The cells that nobody writes hold a huge marker, which made the tolerance huge too."""
    monkeypatch.setitem(PYTHON, "mul", "{0} * {1} + 1")
    run = kernel("x, out", "o = tl.arange(0, 4)\ntl.store(out + o, tl.load(x + o) * 2)", tmp_path)
    for n in (4, 9, 1000):
        assert triton.check(run, 1, dict(x=zeros() + 3, out=zeros(n))).failed == ["output"]


@pytest.mark.parametrize("code,x", [
    ("tl.maximum(-tl.load(x + o), 0.0)", [0, 1, -2, 0]), ("tl.minimum(tl.load(x + o), -0.0)", [0, 1, 2, 0.0]),
    ("tl.max(tl.load(x + o))", [-0.0, 0, -0.0, 0]),
])  # fmt: skip
def test_zero_is_larger_than_minus_zero(code, x, tmp_path):
    run = kernel("x, out", f"o = tl.arange(0, 4)\ntl.store(out + o, 1.0 / {code})", tmp_path)
    report = triton.check(run, 1, dict(x=np.array(x, np.float32), out=zeros()))
    assert not report.failed, report


@pytest.mark.parametrize("line", [
    *(f"for i in range({x}):\n    pass" for x in ("None", "'a'", "(1, 2)", "tl.load", "0, 4, 2**33")),
    *(f"y = out + {x}" for x in ("None", "(1, 2)", "'a'", "tl.float32")), "tl.store(out, 1, value=2)",
])  # fmt: skip
def test_more_compile_errors(line, tmp_path):
    with pytest.raises(triton.CompileError, match="fuzz.py:"):
        triton.check(kernel("out", line, tmp_path), 1, dict(out=zeros()))


def test_a_view_of_the_whole_array_is_the_same_array(tmp_path):
    body = "o = tl.arange(0, 4)\nv = tl.load(x + o)\ntl.store(y + 3 + o * -1, v)"
    x = np.arange(4, dtype=np.float32)
    assert triton.check(kernel("x, y", body, tmp_path), 1, dict(x=x, y=x[:])).failed == ["races"]


def test_a_race_names_the_right_array(tmp_path):
    x, z = zeros(), zeros()
    run = kernel("x, z, y", "tl.store(z + tl.arange(0, 4) * 0, tl.arange(0, 4) * 1.0)", tmp_path)
    assert "in `z`, byte 0" in str(triton.check(run, 1, dict(x=x, z=z, y=x)))


def test_a_kernel_inside_a_function():
    @triton.jit
    def inner(out):
        """A docstring
that starts at the left."""
        tl.store(out + tl.arange(0, 4), 1.0)

    report = triton.check(inner, 1, dict(out=zeros()), expected=dict(out=zeros() + 1))
    assert not report.failed, report
    assert inner.source.text(inner.tree.body[-1].lineno).startswith("tl.store")
