"""The race detector on Thread IR written by hand, so that nothing here depends on the lowering."""

import numpy as np
from helpers import floats

import tiny_triton as triton
from tiny_triton.interp import Memory, ThreadRun
from tiny_triton.ir import Function, Op, Source, Value

SOURCE = Source("by_hand.py", ["shared[tid] = tid", "x = shared[tid ^ 1]", "out[tid] = x"])


def reg(dtype="i32"):
    return Value(dtype)


def shared(kind, address, line, value=None, on=None, offset=0):
    attrs = dict(space="shared", offset=offset)
    if kind == "st":
        return Op("st", [address, value, on], None, line, attrs | {"type": "i32"})
    return Op("ld", [address, on, None if on is None else 0], value, line, attrs)


def run(body, threads=4, seed=None, params=(), memory=None, grid=(1, 1, 1)):
    function = Function("by_hand", list(params), SOURCE, body, dict(threads=threads, shared=64, barriers=1))
    return ThreadRun(function, memory or Memory({}), {}, grid, seed)


def tid_and_address():
    tid, address = reg(), reg()
    return tid, address, [Op("tid", [], tid), Op("mul", [tid, 4], address)]


def neighbour(barrier):
    """Each thread writes its own cell and reads the one next to it. Thread 3 reads cell 4, which nobody writes."""
    tid, address, start = tid_and_address()
    middle = [Op("barrier", [], None, 1, {"id": 0})] if barrier else []
    return [*start, shared("st", address, 1, tid), *middle, shared("ld", address, 2, reg(), offset=4)]


def test_missing_barrier_is_a_race_with_both_lines():
    races = list(run(neighbour(barrier=False)).races.values())
    assert len(races) == 1
    assert (races[0].kind, races[0].address) == ("read after write", 4)
    assert races[0].first == (1, "writes", 1)
    assert races[0].second == (0, "reads", 2)
    assert races[0].count == 3


def test_the_barrier_fixes_it():
    result = run(neighbour(barrier=True))
    assert not result.races and not result.harmless and not result.problems


def test_the_order_of_the_threads_does_not_matter_for_the_verdict():
    for seed in range(5):
        assert len(run(neighbour(False), seed=seed).races) >= 1
        assert not run(neighbour(True), seed=seed).races


def test_one_thread_may_do_what_it_wants_in_its_own_cell():
    tid, address, start = tid_and_address()
    body = [*start, shared("st", address, 1, tid), shared("ld", address, 2, reg()), shared("st", address, 3, 7)]
    assert not run(body).races


def test_two_threads_may_read_the_same_cell():
    assert not run([shared("ld", 0, 1, reg())]).races


def test_same_value_twice_is_harmless_and_different_values_are_not():
    tid, _, start = tid_and_address()
    same = run([*start, shared("st", 0, 1, 7)])
    assert not same.races and [r.kind for r in same.harmless.values()] == ["write after write"]
    different = run([*start, shared("st", 0, 1, tid)])
    assert not different.harmless and [r.kind for r in different.races.values()] == ["write after write"]


def test_nan_written_twice_is_the_same_value():
    result = run([shared("st", 0, 1, float("nan"))])
    assert result.harmless and not result.races


def test_write_after_read():
    tid, address, start = tid_and_address()
    body = [*start, shared("ld", address, 1, reg(), offset=4), shared("st", address, 2, tid)]
    race = next(iter(run(body).races.values()))
    assert race.kind == "write after read"
    assert (race.first[2], race.second[2]) == (1, 2)


def test_an_access_that_is_switched_off_does_not_count():
    tid, address, start = tid_and_address()
    on = reg("i1")
    only_thread_0 = Op("lt", [tid, 1], on, 0, {"type": "i32"})
    body = [*start, only_thread_0, shared("st", 0, 1, 7, on), shared("ld", address, 2, reg(), offset=4)]
    assert not run(body).races  # thread 0 writes cell 0, and nobody reads cell 0


def test_loop_reads_race_with_the_writes_of_the_next_round():
    def loop(barrier_at_the_end):
        tid, address, start = tid_and_address()
        value = reg()
        body = [
            Op("add", [tid, index := reg()], value),
            shared("st", address, 1, value),
            Op("barrier", [], None, 1, {"id": 0}),
            shared("ld", address, 2, reg(), offset=4),
        ]
        if barrier_at_the_end:
            body.append(Op("barrier", [], None, 2, {"id": 1}))
        return [*start, Op("for", [0, 3, 1], None, 1, dict(index=index, phis=[], yields=[]), body)]

    races = list(run(loop(False)).races.values())
    assert [(r.kind, r.first[2], r.second[2]) for r in races] == [("write after read", 2, 1)]
    assert not run(loop(True)).races


def test_threads_at_different_barriers():
    """Two threads run the loop twice, the others once, so they end up at different barriers."""
    tid, _, start = tid_and_address()
    on, rounds = reg("i1"), reg()
    body = [Op("barrier", [], None, 1, {"id": 0})]
    result = run([
        *start, Op("lt", [tid, 2], on, 0, {"type": "i32"}), Op("select", [on, 2, 1], rounds),
        Op("for", [0, rounds, 1], None, 1, dict(index=reg(), phis=[], yields=[]), body),
    ])  # fmt: skip
    assert "different barriers" in result.problems[0]


def test_two_programs_write_the_same_cell():
    out = Value("*i32", (), "out", "out")
    program = reg()
    store = Op("st", [out, program, None], None, 3, dict(type="i32", space="global", offset=0, root="out"))
    body = [Op("ctaid", [], program, 1, {"axis": 0}), store]
    memory = Memory({"out": np.zeros(4, np.int32)}, {"out"})
    result = run(body, threads=1, params=[out], memory=memory, grid=(3, 1, 1))
    race = next(iter(result.races.values()))
    assert (race.kind, race.space) == ("write after write", "global")
    assert race.programs == ((0, 0, 0), (1, 0, 0))


def test_guards_see_writes_and_reads_outside():
    memory = Memory({"x": floats(4), "y": floats(4)})
    out = Value("*f32", (), "x", "x")
    body = [Op("st", [out, 1.0, None], None, 3, dict(type="f32", space="global", offset=16, root="x")),
            Op("ld", [out, None, None], reg("f32"), 2, dict(space="global", offset=-4, root="x"))]  # fmt: skip
    run(body, threads=1, params=[out], memory=memory)
    assert memory.damaged_guards() == [("x", 4, 1)]
    assert {(line, what) for line, what, _ in memory.outside} == {(3, "writes"), (2, "reads")}


def test_a_write_past_every_guard_is_seen_too():
    memory = Memory({"x": floats(4)})
    out = Value("*f32", (), "x", "x")
    store = Op("st", [out, 1.0, None], None, 3, dict(type="f32", space="global", offset=1 << 30, root="x"))
    run([store], threads=1, params=[out], memory=memory)
    assert not memory.damaged_guards()
    assert memory.outside


def test_a_report_shows_both_source_lines():
    report = triton.Report(SOURCE)
    assert report.place((3, "writes", 1)) == "thread 3  writes   by_hand.py:1    shared[tid] = tid"
