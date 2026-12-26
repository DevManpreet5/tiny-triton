"""The PTX on a real GPU. Skipped on the laptop, run on Kaggle by kaggle/run.py."""

import numpy as np
import pytest
from helpers import example, floats, run
from kernels import write_kernel
from test_examples import ATTENTION, MATMUL, SOFTMAX
from test_fuzz import arguments, load_kernel
from test_planted_bugs import BARRIERS, PLANTED, SIZES

import tiny_triton as triton
from tiny_triton import runtime
from tiny_triton.interp import MARKER, kind_of
from tiny_triton.ptx import Ptx

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("n", [1, 37, 1000, 1023, 1024, 1_000_003])
def test_vector_add(n):
    report = triton.check(**example("vector_add").case(n, 1024), gpu=True)
    assert not report.failed, report


@pytest.mark.parametrize("sizes", [*SOFTMAX, (100, 1001, 4, 1024)], ids=str)
@pytest.mark.parametrize("num_warps", [1, 4, 32])
def test_softmax(sizes, num_warps):
    report = triton.check(**example("softmax").case(*sizes), num_warps=num_warps, gpu=True)
    assert not report.failed, report


@pytest.mark.parametrize("sizes", [*MATMUL, (300, 211, 129, 32, 32, 32)], ids=str)
@pytest.mark.parametrize("num_warps", [1, 4, 8])
def test_matmul(sizes, num_warps):
    report = triton.check(**example("matmul").case(*sizes), num_warps=num_warps, gpu=True)
    assert not report.failed, report


@pytest.mark.parametrize("sizes", [*ATTENTION, (300, 100, 64, 8, 128, 32)], ids=str)
def test_attention(sizes):
    report = triton.check(**example("attention").case(*sizes), gpu=True)
    assert not report.failed, report


def test_plus_minus_times_divide_and_sqrt_give_the_same_bits_as_the_interpreters(tmp_path):
    text = """import tiny_triton as triton
import tiny_triton.language as tl


@triton.jit
def fuzz(x_ptr, y_ptr):
    offs = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = tl.load(x_ptr + offs)
    y = tl.load(x_ptr + 65536 + offs)
    tl.store(y_ptr + offs, tl.sqrt(tl.abs((x * y + x) / y - 0.3)))
"""
    args = dict(x_ptr=floats(131072), y_ptr=np.zeros(65536, np.float32))
    kernel = load_kernel(text, tmp_path)
    x, y = args["x_ptr"][:65536], args["x_ptr"][65536:]
    wanted = np.sqrt(np.abs((x * y + x) / y - np.float32(0.3)))
    kernel[(256,)](**args)
    np.testing.assert_array_equal(args["y_ptr"], wanted)


@pytest.mark.parametrize("seed", range(200))
def test_random_kernel(seed, tmp_path):
    kernel = load_kernel(write_kernel(seed), tmp_path)
    num_warps, args = [1, 2, 4][seed % 3], arguments()
    report = triton.check(kernel, (2,), args, num_warps, gpu=True)
    assert not report.failed, f"{write_kernel(seed)}\n{report}"
    wanted = run(kernel, (2,), args, num_warps)
    kernel[(2,)](**args, num_warps=num_warps)  # fills the arrays in args
    for name in ("out_ptr", "iout_ptr"):
        written = wanted[name] != MARKER[kind_of(args[name])]
        np.testing.assert_array_equal(args[name][written], wanted[name][written])


@pytest.mark.parametrize("bug", [b for b in PLANTED if "1 GiB" not in b])
def test_planted_bug_is_caught(bug, tmp_path):
    """The GPU run has no race check. Everything else has to be found here too. (Not the write 1 GiB past the end: on
    a real GPU that can hit somebody else's memory.)"""
    name, edits, checks = PLANTED[bug]
    report = triton.check(**example(name, tmp_path, edits=edits).case(*SIZES[name]), gpu=True)
    assert report.failed == [c for c in checks if c != "races"], report


@pytest.mark.parametrize("name,number", BARRIERS)
def test_dropped_barrier_still_runs(name, number, record_property):
    """Not a test of right or wrong: it records how often an output test on a real GPU would notice."""
    case = example(name).case(*SIZES[name])
    wrong = sum(bool(triton.check(**case, drop=number, gpu=True).failed) for _ in range(50))
    record_property("wrong_of_50", wrong)


def test_broken_ptx_shows_the_log_and_the_line():
    case = example("vector_add").case()
    ptx = Ptx(case["kernel"].compile(case["kernel"].bind((), case["args"])[0]).thread)
    ptx.lines = [(text.replace("add.rn.f32", "add.wrong.f32"), line) for text, line in ptx.lines]
    cuda = runtime.driver()
    cuda.context()
    with pytest.raises(triton.CompileError) as error:
        cuda.load(ptx, "vector_add")
    print(error.value)
    assert "PTX line" in str(error.value) and "add.wrong.f32" in str(error.value)


def test_torch_tensors():
    torch = pytest.importorskip("torch")
    case = example("matmul").case(65, 70, 33)
    args = {k: torch.from_numpy(v).cuda() if isinstance(v, np.ndarray) else v for k, v in case["args"].items()}
    case["kernel"][case["grid"]](**args)
    np.testing.assert_allclose(args["c_ptr"].cpu().numpy(), case["expected"]["c_ptr"], rtol=1e-5, atol=1e-5)


def test_torch_tensors_on_the_cpu_are_refused():
    torch = pytest.importorskip("torch")
    case = example("vector_add").case()
    args = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in case["args"].items()}
    with pytest.raises(triton.CompileError, match="contiguous torch tensor on the GPU"):
        case["kernel"][case["grid"]](**args)
