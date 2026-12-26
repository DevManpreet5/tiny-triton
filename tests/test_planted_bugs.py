"""Test the tests: break kernels on purpose. Every bug has to be caught, and by the check that is meant for it."""

import numpy as np
import pytest
from helpers import example

import tiny_triton as triton

SIZES = dict(
    vector_add=(1000, 256),
    softmax=(9, 60, 4, 64),
    matmul=(40, 37, 50, 32, 32, 16),
    attention=(20, 50, 40, 16, 64, 32),
)
BARRIERS = [("softmax", i) for i in range(4)] + [("matmul", i) for i in range(2)]
BARRIERS += [("attention", i) for i in range(8)]


@pytest.mark.parametrize("name", SIZES)
def test_an_unbroken_kernel_passes(name):
    report = triton.check(**example(name).case(*SIZES[name]))
    assert not report.failed and not report.notes, report


def test_the_list_of_barriers_is_complete():
    for name, sizes in SIZES.items():
        case = example(name).case(*sizes)
        compiled = case["kernel"].compile(case["kernel"].bind((), case["args"])[0])
        assert compiled.thread.attrs["barriers"] == len([n for n, _ in BARRIERS if n == name])


@pytest.mark.parametrize("name,number", BARRIERS)
def test_dropped_barrier_is_caught_only_by_the_race_check(name, number):
    report = triton.check(**example(name).case(*SIZES[name]), drop=number)
    assert report.failed == ["races"], report
    assert "The output is still right" in str(report)


PLANTED = {
    # name of the bug: (example, edits, the checks that must catch it)
    "add: no mask on the store": ("vector_add", [("x + y, mask=mask)", "x + y)")], ["guards"]),
    "add: no mask on a load": ("vector_add", [("x_ptr + offsets, mask=mask)", "x_ptr + offsets)")], ["guards"]),
    "add: mask is off by one": ("vector_add", [("offsets < n\n", "offsets < n - 1\n")], ["output"]),
    "add: mask lets one too many through": ("vector_add", [("offsets < n\n", "offsets <= n\n")], ["guards"]),
    "add: 1 GiB past the end": ("vector_add", [("tl.store(z_ptr + offsets", "tl.store(z_ptr + offsets + 268435456")],
                                ["output", "guards"]),
    "add: programs overlap": ("vector_add", [("program_id(0) * BLOCK", "program_id(0) * (BLOCK // 2)")],
                              ["output"]),
    "softmax: programs overlap": ("softmax", [("program_id(0) * ROWS", "program_id(0) * (ROWS // 2)")], ["output"]),
    "softmax: no mask on the load": ("softmax", [("mask=mask, other=-float(\"inf\"))", "mask=row < rows)")],
                                     ["output", "guards"]),
    "softmax: no `other`": ("softmax", [(", other=-float(\"inf\")", "")], ["output"]),
    "matmul: loop stops one tile early": ("matmul", [("range(0, K, BK)", "range(0, K - BK, BK)")], ["output"]),
    "matmul: loop starts one tile late": ("matmul", [("range(0, K, BK)", "range(BK, K, BK)")], ["output"]),
    "matmul: no mask on the store": ("matmul", [("acc, mask=(row < M) & (col < N))", "acc, mask=row < M)")],
                                     ["output", "guards", "races"]),
}  # fmt: skip


@pytest.mark.parametrize("bug", PLANTED)
def test_planted_bug_is_caught(bug, tmp_path):
    name, edits, checks = PLANTED[bug]
    report = triton.check(**example(name, tmp_path, edits=edits).case(*SIZES[name]))
    assert report.failed == checks, report


def test_overlapping_programs_are_a_race_when_the_values_differ(tmp_path):
    """Every program writes its own number to cell 0. Which one stays is up to the hardware."""
    edits = [("tl.store(z_ptr + offsets, x + y, mask=mask)", "tl.store(z_ptr + tl.arange(0, BLOCK), x + y)")]
    case = example("vector_add", tmp_path, edits=edits).case(1024, 256)
    case["expected"] = {}
    report = triton.check(**case)
    assert report.failed == ["races"] and "programs (0, 0, 0) and (1, 0, 0)" in str(report)


def test_overlap_with_the_same_values_is_only_a_note(tmp_path):
    """Two programs compute the same row and store the same numbers. Wasteful, but the output can't change."""
    edits = [("program_id(0) * ROWS", "program_id(0) * (ROWS - 1)")]
    report = triton.check(**example("softmax", tmp_path, edits=edits).case(*SIZES["softmax"]))
    assert not report.failed and "harmless" in str(report)


def test_stopping_early_is_invisible_when_the_last_tile_is_not_needed(tmp_path):
    """Why the sizes in SIZES are odd: here the loop does not reach the last partial tile, at a round size it would
    still be right."""
    edits = [("range(0, K, BK)", "range(0, K - BK + 1, BK)")]
    module = example("matmul", tmp_path, edits=edits)
    assert not triton.check(**module.case(32, 32, 32, 32, 32, 16)).failed
    assert triton.check(**module.case(32, 32, 33, 32, 32, 16)).failed == ["output"]


def test_dropping_a_barrier_that_does_not_exist():
    with pytest.raises(ValueError, match="has 4, counted from 0"):
        triton.check(**example("softmax").case(*SIZES["softmax"]), drop=4)


def test_a_kernel_that_writes_nothing(tmp_path):
    edits = [("x + y, mask=mask)", "x + y, mask=offsets < 0)")]
    report = triton.check(**example("vector_add", tmp_path, edits=edits).case(*SIZES["vector_add"]))
    assert report.failed == ["output"] and "never written" in str(report)


def test_wrong_output_by_a_little(tmp_path):
    edits = [("x + y, mask", "x + y * 1.0001, mask")]
    assert triton.check(**example("vector_add", tmp_path, edits=edits).case(*SIZES["vector_add"])).failed == ["output"]
    assert np.float32(1.0001) != 1
