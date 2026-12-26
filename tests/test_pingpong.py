"""The model of the ping-pong bug: only the schedule and the rounding step together are wrong."""

import importlib.util
import pathlib

import pytest

from tiny_triton.interp import Memory, ThreadRun

PATH = pathlib.Path(__file__).resolve().parent.parent / "demos" / "pingpong.py"
spec = importlib.util.spec_from_file_location("pingpong", PATH)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


@pytest.mark.parametrize("rounds", [1, 2, 7])
@pytest.mark.parametrize("pingpong,rounding", [(False, False), (True, False), (False, True)])
def test_fine_alone(pingpong, rounding, rounds):
    report = demo.check(pingpong, rounding, rounds)
    assert not report.failed, report


@pytest.mark.parametrize("rounds", [1, 2, 7])
def test_together_they_race(rounds):
    report = demo.check(True, True, rounds)
    assert report.failed == ["races"], report
    assert "scale[t] = abs(v)" in str(report) and "v = v / max(scale)" in str(report)


def test_the_output_depends_on_the_order_of_the_threads():
    """All at the same speed it comes out right. In a shuffled order it does not."""
    results = set()
    for seed in (None, 0, 1, 2):
        arrays, scalars = demo.inputs(6)
        memory = Memory(arrays, {"y_ptr"})
        ThreadRun(demo.build(True, True), memory, scalars, (1, 1, 1), seed)
        results.add(memory.array("y_ptr").tobytes())
    assert len(results) > 1


@pytest.mark.gpu
@pytest.mark.parametrize("pingpong,rounding", [(False, False), (True, False), (False, True)])
def test_fine_alone_on_the_gpu(pingpong, rounding):
    report = demo.check(pingpong, rounding, gpu=True)
    assert not report.failed, report


@pytest.mark.gpu
def test_together_on_the_gpu(record_property):
    """Not right or wrong: records how often an output test on a real GPU would notice."""
    record_property("wrong_of_50", sum(bool(demo.check(True, True, gpu=True).failed) for _ in range(50)))
