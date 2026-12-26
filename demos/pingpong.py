"""A small model of the ping-pong bug in Triton, https://devmanpreet5-portfolio.vercel.app/blog2/

Ping-pong splits the threads into two halves and lets one run a barrier ahead of the other. While one half reads
or writes shared memory, the other half multiplies. This is safe as long as the loop has only the barriers that the
schedule was made for. A step that brings its own barrier shifts the halves against each other.

This is Thread IR written by hand, because our language can't say "only this half waits". It is a model of the
schedule, not of the machine code in the post. There the write of the next tile met the read of the current one.
Here the first thing to break is the table of the rounding step.

    uv run python demos/pingpong.py
"""

import numpy as np

from tiny_triton import Compiled, Report, compare
from tiny_triton.interp import Memory, ThreadRun
from tiny_triton.ir import Function, Op, Source, Value
from tiny_triton.ptx import Ptx
from tiny_triton.runtime import driver, run_gpu

THREADS, HALF, SCALES = 64, 32, 64 * 4  # one warp in each half. The scales start after the tile, at byte 256.

# What one thread does. The reports point into this text.
STEPS = """
tile[t] = x[t]
for i in range(rounds):
    s = sum(tile)               # memory step: every thread reads the tile
    total += s * (t + 1)        # multiply step: only registers
    v = x[(i + 1) * 64 + t]; scale[t] = abs(v)      # rounding, part 1
    v = v / max(scale)          # rounding, part 2: reads all scales
    tile[t] = v                 # memory step: write the next tile
    total += 1                  # multiply step
y[t] = total
"""
FIRST_LINE = next(n for n, line in enumerate(open(__file__), 1) if line.startswith("STEPS")) + 1
SOURCE = Source(__file__, STEPS.strip("\n").split("\n"), FIRST_LINE)
FILL, LOOP, READ, MULTIPLY, SHARE, ROUND, WRITE, SECOND, STORE = range(FIRST_LINE, FIRST_LINE + 9)


class Builder:
    def __init__(self):
        self.body = []

    def op(self, kind, line, args=(), dtype=None, name="", **attrs):
        out = Value(dtype, (), name) if dtype else None
        self.body.append(Op(kind, list(args), out, line, attrs))
        return out

    def barrier(self, line):
        """They all have the number 0: on the GPU every one of them can meet every other one."""
        self.op("barrier", line, id=0)

    def loop(self, line, high, inits, make_body):
        """make_body(index, phis) returns the next values. Without inits it is a way to say `if`."""
        around, self.body = self.body, []
        index, phis = Value("i32", (), "i"), [Value("f32", (), "total") for _ in inits]
        yields = make_body(index, phis) or []
        op = Op("for", [0, high, 1, *inits], None, line, dict(index=index, phis=phis, yields=yields), self.body)
        self.body = [*around, op]
        return phis

    def reduce(self, line, how, address, count, start):
        """Read `count` cells of shared memory one after the other."""

        def body(j, phis):
            cell = self.op("add", line, [self.op("mul", line, [j, 4], "i32"), address], "i32")
            value = self.op("ld", line, [cell, None, None], "f32", space="shared", offset=0)
            return [self.op(how, line, [phis[0], value], "f32")]

        return self.loop(line, count, [start], body)[0]


def build(pingpong, rounding):
    b = Builder()
    x_ptr, y_ptr = (Value("*f32", (), n, n) for n in ("x_ptr", "y_ptr"))
    n, rounds = Value("i32", (), "n"), Value("i32", (), "rounds")
    t, smem = b.op("tid", FILL, (), "i32", "t"), b.op("smem", FILL, (), "i32", "smem")
    mine = b.op("add", FILL, [b.op("mul", FILL, [t, 4], "i32"), smem], "i32")
    factor = b.op("cast", FILL, [b.op("add", FILL, [t, 1], "i32")], "f32")
    first_half = b.op("lt", FILL, [t, HALF], "i1", type="i32")

    def load_x(line, tile):
        at = b.op("add", line, [b.op("mul", line, [tile, THREADS], "i32"), t], "i32")
        there = b.op("lt", line, [at, n], "i1", type="i32")
        address = b.op("add", line, [x_ptr, at], "*f32")
        return b.op("ld", line, [address, there, 0.0], "f32", space="global", offset=0, root="x_ptr")

    def share(line, value, offset):
        b.op("st", line, [mine, value, None], type="f32", space="shared", offset=offset)

    def only(half, line):
        """One more barrier for one half. This is what puts the halves one step apart."""
        times = b.op("select", line, [first_half, *half], "i32")
        b.loop(line, times, [], lambda i, _: b.barrier(line))

    def one_round(i, phis):
        s = b.reduce(READ, "add", smem, THREADS, 0.0)
        b.barrier(READ)
        total = b.op("add", MULTIPLY, [phis[0], b.op("mul", MULTIPLY, [s, factor], "f32")], "f32")
        b.barrier(MULTIPLY)
        value = load_x(WRITE, b.op("add", WRITE, [i, 1], "i32"))
        if rounding:
            share(SHARE, b.op("abs", SHARE, [value], "f32"), SCALES)
            b.barrier(SHARE)  # the one that ping-pong did not plan for
            table = b.op("add", ROUND, [smem, SCALES], "i32")
            scale = b.reduce(ROUND, "max", table, THREADS, 1.0)
            value = b.op("div", ROUND, [value, scale], "f32")
        share(WRITE, value, 0)
        b.barrier(WRITE)
        total = b.op("add", SECOND, [total, 1.0], "f32")
        b.barrier(SECOND)
        return [total]

    share(FILL, load_x(FILL, 0), 0)
    b.barrier(FILL)
    if pingpong:
        only((0, 1), LOOP)
    total = b.loop(LOOP, rounds, [0.0], one_round)[0]
    if pingpong:
        only((1, 0), LOOP)
    out = b.op("add", STORE, [y_ptr, t], "*f32")
    b.op("st", STORE, [out, total, None], type="f32", space="global", offset=0, root="y_ptr")
    attrs = dict(threads=THREADS, shared=2 * SCALES, barriers=1)
    return Function("pingpong", [x_ptr, y_ptr, n, rounds], SOURCE, b.body, attrs)


def inputs(rounds):
    x = np.random.default_rng(0).integers(1, 9, size=(rounds, THREADS)).astype(np.float32)
    x *= 1 + np.arange(rounds, dtype=np.float32)[:, None]  # every round has its own largest value ...
    x[:, HALF:] += 100  # ... and it always comes from the half that is behind
    x = x.reshape(-1)
    return dict(x_ptr=x, y_ptr=np.zeros(THREADS, np.float32)), dict(n=x.size, rounds=rounds)


def expected(x, rounds, rounding):
    tiles = x.reshape(rounds, THREADS).astype(np.float64)
    if rounding:
        tiles[1:] /= np.maximum(tiles[1:].max(axis=1, keepdims=True), 1)
    return tiles.sum() * np.arange(1, THREADS + 1) + rounds


def check(pingpong, rounding, rounds=6, gpu=False):
    function, (arrays, scalars) = build(pingpong, rounding), inputs(rounds)
    memory, report = Memory(arrays, {"y_ptr"}), Report(SOURCE)
    if gpu:
        compiled = Compiled.__new__(Compiled)
        # bar.sync promises that all threads stand at the same instruction. Here the halves do not.
        ptx, cuda = Ptx(function), driver()
        ptx.lines = [(text.replace("bar.sync", "barrier.sync"), line) for text, line in ptx.lines]
        compiled.thread, compiled.loaded = function, {cuda.context(): cuda.load(ptx, function.name)}
        run_gpu(compiled, memory, scalars, (1, 1, 1))
    run = None if gpu else ThreadRun(function, memory, scalars, (1, 1, 1))
    wanted = dict(y_ptr=expected(arrays["x_ptr"], rounds, rounding))
    compare(report, memory, wanted, {"y_ptr"}, " on the GPU" if gpu else "")
    for race in run.races.values() if run else ():
        end = "" if "output" in report.failed else " The output is still right here, so an output test can miss this."
        lines = report.place(race.first), report.place(race.second), f"no barrier between them.{end}"
        report.add("races", "RACE", f"{race.kind} in shared memory, byte {race.address}", *lines)
    report.also = "" if gpu else ", 0 races"
    return report


def main():
    for pingpong, rounding in ((False, False), (True, False), (False, True), (True, True)):
        print(f"ping-pong {'on ' if pingpong else 'off'}  rounding step {'on' if rounding else 'off'}")
        print(check(pingpong, rounding), end="\n\n")


if __name__ == "__main__":
    main()
