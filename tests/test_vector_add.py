import numpy as np
import pytest
from helpers import example, run

import tiny_triton as triton

SIZES = [1, 37, 1000, 1023, 1024]


@pytest.mark.parametrize("n", SIZES)
def test_block_ir_matches_numpy(n):
    case = example("vector_add").case(n)
    out = run(case["kernel"], case["grid"], case["args"])
    np.testing.assert_array_equal(out["z_ptr"], case["args"]["x_ptr"] + case["args"]["y_ptr"])


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("num_warps", [1, 4])
def test_thread_ir_gives_the_same_bits(n, num_warps):
    case = example("vector_add").case(n)
    block = run(case["kernel"], case["grid"], case["args"], num_warps)
    for seed in (None, 0, 1):
        threads = run(case["kernel"], case["grid"], case["args"], num_warps, "threads", seed)
        np.testing.assert_array_equal(threads["z_ptr"], block["z_ptr"])


@pytest.mark.parametrize("n,block", [(37, 16), (37, 64), (1000, 1024)])
def test_check_passes(n, block):
    report = triton.check(**example("vector_add").case(n, block))
    assert not report.failed, report
