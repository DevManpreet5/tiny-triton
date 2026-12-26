"""The PTX text on the laptop. It has to give the same bits as the Thread IR."""

import numpy as np
import pytest
from helpers import example
from kernels import write_kernel
from ptx_simulator import Simulator
from test_fuzz import arguments, load_kernel
from test_planted_bugs import SIZES

import tiny_triton as triton
from tiny_triton.interp import Memory, ThreadRun
from tiny_triton.ptx import Ptx


def compare(kernel, grid, args, num_warps=4, change=lambda text: text, exact=True, **_):
    """Run Thread IR and PTX. Returns the names of the arrays that differ."""
    kinds, arrays, scalars = kernel.bind((), args)
    compiled, axes = kernel.compile(kinds, num_warps), triton.three_axes(grid)
    ours, theirs = Memory(arrays, compiled.outputs), Memory(arrays, compiled.outputs)
    ThreadRun(compiled.thread, ours, scalars, axes)
    values = {n: a for n, a in theirs.addresses().items()} | scalars
    params = [values[p.name] for p in compiled.thread.params]
    Simulator(change(Ptx(compiled.thread).text())).run(theirs, params, compiled.thread.attrs["threads"], axes)
    limit = 0 if exact else 1e-6
    return [n for n in arrays if not np.allclose(ours.array(n), theirs.array(n), limit, 0, equal_nan=True)]


@pytest.mark.parametrize("name", SIZES)
def test_examples(name):
    assert compare(**example(name).case(*SIZES[name])) == []


@pytest.mark.parametrize("seed", range(60))
def test_random_kernels(seed, tmp_path):
    kernel = load_kernel(write_kernel(seed), tmp_path)
    assert compare(kernel, (2,), arguments(), [1, 2, 4][seed % 3]) == []


CHANGES = {
    "wrong comparison": ("setp.lt.s32", "setp.le.s32"),
    "max becomes min": ("max.f32", "min.f32"),
    "one barrier less": ("    bar.sync 0;\n", ""),
    "load from the wrong place": ("ld.shared.f32 %f5, [%r", "ld.shared.f32 %f5, [%r1+4+%r"),
    "an instruction that does not exist": ("ex2.approx.f32", "exp.f32"),
    "float math on ints": ("sub.rn.f32", "sub.s32"),
}


@pytest.mark.parametrize("change", CHANGES)
def test_the_simulator_notices(change):
    """Test the test: break the text and it must not pass."""
    old, new = CHANGES[change]
    case = example("softmax").case(*SIZES["softmax"])

    def edit(text):
        assert old in text, change
        return text.replace(old, new)

    try:
        different = compare(**case, change=edit)
    except (AssertionError, KeyError, ValueError) as error:
        assert change not in str(error)
    else:
        assert different
