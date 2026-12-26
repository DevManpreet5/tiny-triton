"""Softmax and matmul: Block IR, Thread IR and numpy have to agree, also at odd sizes."""

import numpy as np
import pytest
from helpers import example, floats, run

import tiny_triton as triton
from tiny_triton.interp import Memory

SOFTMAX = [(1, 1, 1, 128), (3, 37, 2, 64), (4, 128, 4, 128), (5, 200, 4, 256), (9, 30, 8, 32), (3, 1000, 1, 1024)]
MATMUL = [(1, 1, 1, 16, 16, 16), (37, 41, 23, 16, 32, 16), (32, 32, 32, 32, 32, 32), (33, 70, 65, 32, 64, 32)]

ATTENTION = [(1, 1, 1, 1, 16, 16), (7, 33, 20, 8, 64, 16), (20, 50, 40, 16, 64, 32), (16, 128, 32, 8, 128, 32)]


@pytest.mark.parametrize("sizes", SOFTMAX, ids=str)
@pytest.mark.parametrize("num_warps", [1, 4])
def test_softmax(sizes, num_warps):
    report = triton.check(**example("softmax").case(*sizes), num_warps=num_warps)
    assert not report.failed, report


@pytest.mark.parametrize("sizes", MATMUL, ids=str)
def test_matmul(sizes):
    report = triton.check(**example("matmul").case(*sizes))
    assert not report.failed, report


@pytest.mark.parametrize("num_warps", [1, 2, 8, 32])
def test_matmul_with_other_warps(num_warps):
    report = triton.check(**example("matmul").case(20, 20, 20, 16, 16, 16), num_warps=num_warps)
    assert not report.failed, report


@pytest.mark.parametrize("sizes", ATTENTION, ids=str)
def test_attention(sizes):
    report = triton.check(**example("attention").case(*sizes))
    assert not report.failed, report


def test_matmul_of_whole_numbers_is_exact():
    """Small whole numbers have no rounding, so here nothing may be off at all."""
    case = example("matmul").case(33, 17, 40)
    rng = np.random.default_rng(1)
    for name in ("a_ptr", "b_ptr"):
        case["args"][name] = rng.integers(-8, 8, case["args"][name].shape).astype(np.float32)
    wanted = case["args"]["a_ptr"] @ case["args"]["b_ptr"]
    for how in ("block", "threads"):
        out = run(case["kernel"], case["grid"], case["args"], how=how)
        np.testing.assert_array_equal(out["c_ptr"], wanted)


def test_softmax_of_large_numbers_does_not_overflow():
    case = example("softmax").case(2, 64, 2, 64)
    case["args"]["x_ptr"] = floats(2, 64) * 1000
    case["expected"] = {}
    assert not triton.check(**case).failed


def test_a_run_does_not_change_the_arrays_of_the_caller():
    case = example("softmax").case(2, 64, 2, 64)
    before = case["args"]["x_ptr"].copy(), case["args"]["y_ptr"].copy()
    triton.check(**case)
    np.testing.assert_array_equal(case["args"]["x_ptr"], before[0])
    np.testing.assert_array_equal(case["args"]["y_ptr"], before[1])


def test_outputs_start_with_a_marker():
    memory = Memory({"y": np.zeros(4, np.float32)}, {"y"})
    assert (memory.array("y") == np.float32(-1.2345678e30)).all()
