"""Runs kernels on a laptop: Block IR in numpy, Thread IR thread by thread, and the race detector.

All arrays of a run live in one `Memory` with guard areas around them. The GPU run uses the same layout.
"""

import ctypes
import itertools
import math
import random
from collections import Counter

import numpy as np

from .ir import Value
from .lower import UNDEFINED

GUARD = 8192  # cells of 4 bytes on both sides of every array, so 32 KB
GUARD_VALUE = 0xDEADBEEF
MARKER = {"f32": -1.2345678e30, "i32": -1234567890}  # fills outputs before a run, to find cells never written
NUMPY = {"f32": np.float32, "i32": np.int32}


class Memory:
    """Every array of one run in a row, each between two guard areas."""

    def __init__(self, arrays, outputs=()):
        self.arrays, self.start, position = arrays, {}, GUARD
        for name, array in arrays.items():
            self.start[name] = position
            position += array.size + GUARD
        self.cells = np.full(position, GUARD_VALUE, np.uint32)
        self.views = {"f32": self.cells.view(np.float32), "i32": self.cells.view(np.int32)}
        self.inside = np.zeros(position, bool)
        self.outside = Counter()  # (line, "reads" or "writes", array) -> how many cells
        for name, array in arrays.items():
            dtype = "f32" if array.dtype == np.float32 else "i32"
            cells = slice(self.start[name], self.start[name] + array.size)
            self.views[dtype][cells] = MARKER[dtype] if name in outputs else array.reshape(-1)
            self.inside[cells] = True

    def addresses(self):
        """The address in bytes that a kernel gets for each array."""
        return {name: start * 4 for name, start in self.start.items()}

    def array(self, name):
        like, start = self.arrays[name], self.start[name]
        view = self.views["f32" if like.dtype == np.float32 else "i32"]
        return view[start : start + like.size].reshape(like.shape).copy()

    def damaged_guards(self):
        """(array, position of the first changed cell, counted from the start of the array, number of cells)"""
        found = []
        for name, array in self.arrays.items():
            start, end = self.start[name], self.start[name] + array.size
            for low, high in ((start - GUARD, start), (end, end + GUARD)):
                changed = np.flatnonzero(self.cells[low:high] != GUARD_VALUE)
                # A guard between two arrays counts for the closer one.
                near = changed[changed >= GUARD // 2] if low < start else changed[changed < GUARD // 2]
                if len(near):
                    found.append((name, int(near[0]) + low - start, len(near)))
        return found

    def reach(self, cells, line, what, root):
        """Which of these cells exist at all. Remembers the ones that are not inside an array."""
        exists = (cells >= 0) & (cells < len(self.cells))
        good = exists & self.inside[np.where(exists, cells, 0)]
        if not good.all():
            self.outside[line, what, root] += int((~good).sum())
        return exists


def quiet(function):
    def run(*args):
        with np.errstate(all="ignore"):
            return function(*args)

    return run


# How numpy does each op that works element by element. `max` and `min` ignore NaN, like tl.maximum and PTX.
ELEMENTWISE = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "max": np.fmax, "min": np.fmin,
    "and": np.bitwise_and, "neg": np.negative, "abs": np.abs, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
    "select": np.where, "lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal,
    "eq": np.equal, "ne": np.not_equal,
}  # fmt: skip


@quiet
def run_block(function, memory, scalars, grid):
    """Block IR in numpy, one program after the other. This is the reference."""
    start = memory.addresses()
    for z, y, x in itertools.product(*(range(n) for n in reversed(grid))):
        env = {p: start[p.name] if p.name in start else NUMPY[p.dtype](scalars[p.name]) for p in function.params}
        _run_block(function.body, env, memory, (x, y, z))


def _run_block(body, env, memory, program):
    def get(x):
        return env[x] if isinstance(x, Value) else x

    for op in body:
        kind, attrs, args = op.kind, op.attrs, [get(a) for a in op.args]
        if kind == "for":
            low, high, step, *inits = args
            env.update(zip(attrs["phis"], inits))
            for i in range(int(low), int(high), step):
                env[attrs["index"]] = np.int32(i)
                _run_block(op.body, env, memory, program)
                env.update(zip(attrs["phis"], [get(y) for y in attrs["yields"]]))
            continue
        if kind in ("load", "store"):
            shape, root = op.args[0].shape, op.args[0].root
            cells = np.broadcast_to(np.asarray(args[0]) // 4, shape)
            mask = args[2 if kind == "store" else 1]
            on = np.broadcast_to(True if mask is None else mask, shape)
            exists = np.zeros(shape, bool)
            exists[on] = memory.reach(cells[on], op.line, kind + "s", root)
            view = memory.views[op.args[0].dtype[1:]]
            if kind == "store":
                view[cells[exists]] = np.broadcast_to(args[1], shape)[exists]
                continue
            other = UNDEFINED[op.out.dtype] if args[2] is None else args[2]
            result = np.array(np.broadcast_to(other, shape), NUMPY[op.out.dtype])
            result[on] = UNDEFINED[op.out.dtype]
            result[exists] = view[cells[exists]]
            env[op.out] = result
            continue
        shape, dtype = op.out.shape, NUMPY.get(op.out.dtype)
        if kind == "program_id":
            result = np.int32(program[attrs["axis"]])
        elif kind == "arange":
            result = np.arange(attrs["start"], attrs["start"] + shape[0], dtype=np.int32)
        elif kind == "full":
            result = np.full(shape, args[0], dtype)
        elif kind == "cast":
            result = np.asarray(args[0], dtype)
        elif kind == "expand":
            result = np.reshape(args[0], shape)
        elif kind == "broadcast":
            result = np.broadcast_to(args[0], shape)
        elif kind == "reduce" and attrs["how"] == "max":
            result = np.fmax.reduce(args[0], axis=attrs["axis"])
        elif kind == "reduce":  # add in double precision and round once, so the reference is as exact as it can be
            wide = np.float64 if op.out.dtype == "f32" else np.int64
            result = np.sum(args[0], axis=attrs["axis"], dtype=wide).astype(dtype)
        elif kind == "dot":
            result = (args[0].astype(np.float64) @ args[1].astype(np.float64)).astype(dtype)
        elif op.out.dtype[0] == "*":
            result = np.asarray(args[0], np.int64) + np.asarray(args[1], np.int64) * 4
        else:
            typed = NUMPY.get(op.dtype, bool)
            args = [a if isinstance(x, Value) else typed(a) for x, a in zip(op.args, args)]
            result = ELEMENTWISE[kind](*args)
        env[op.out] = result


# Thread IR. Each op becomes one line of Python, and a kernel becomes one generator function.

NAN = float("nan")
LOG2_E = ctypes.c_float(math.log2(math.e)).value


def f32(x):
    """Round to single precision. For + - * / and sqrt this gives exactly what float32 hardware gives."""
    return ctypes.c_float(x).value


def i32(x):
    return (x + 2147483648 & 4294967295) - 2147483648


def div(a, b):
    if b == 0:
        return NAN if a == 0 or a != a else math.copysign(math.inf, a) * math.copysign(1, b)
    return a / b


def exp(x):
    """The same two steps as in ptx.py: 2 ^ (x * log2(e))."""
    y = f32(x * LOG2_E)
    return math.inf if y > 1000 else 2.0**y


def log(x):
    return math.log(x) if x > 0 else -math.inf if x == 0 else NAN


def fmax(a, b):
    return b if a != a or b > a else a


def fmin(a, b):
    return b if a != a or b < a else a


PYTHON = {
    "add": "{0} + {1}", "sub": "{0} - {1}", "mul": "{0} * {1}", "div": "div({0}, {1})", "neg": "-{0}",
    "abs": "abs({0})", "exp": "exp({0})", "log": "log({0})", "sqrt": "({0} ** 0.5 if {0} >= 0 else NAN)",
    "fma": "{0} * {1} + {2}",
    "max": "max({0}, {1})", "min": "min({0}, {1})", "and": "{0} & {1}", "shr": "{0} >> {1}", "cast": "{0}",
    "select": "{1} if {0} else {2}", "lt": "{0} < {1}", "le": "{0} <= {1}", "gt": "{0} > {1}", "ge": "{0} >= {1}",
    "eq": "{0} == {1}", "ne": "{0} != {1}", "tid": "tid", "smem": "0", "ctaid": "program[{axis}]",
}  # fmt: skip
# Python computes these with more bits than the GPU, so the result has to be rounded.
ROUNDED = {"add", "sub", "mul", "div", "neg", "exp", "log", "sqrt", "fma", "cast"}


def to_python(function):
    """The source of a generator that runs one thread. It yields a barrier's id when it gets there. With `step` on,
    it also yields None after every memory access, so that all threads can move at the same speed."""
    names, lines = {}, []

    def name(x):
        if isinstance(x, Value):
            return names.setdefault(x, f"r{len(names)}")
        return "NAN" if x != x else repr(x)

    def write(body, tab):
        for op in body:
            args, out = [name(a) for a in op.args], name(op.out) if op.out else ""
            if op.kind == "for":
                phis = [name(p) for p in op.attrs["phis"]]
                lines.extend(f"{tab}{p} = {a}" for p, a in zip(phis, args[3:]))
                lines.append(f"{tab}for {name(op.attrs['index'])} in range({', '.join(args[:3])}):")
                write(op.body, tab + "    ")
                yields = [name(y) for y in op.attrs["yields"]]
                lines.append(f"{tab}    {', '.join(phis) or '_'} = {', '.join(yields) or '0'}")
            elif op.kind == "barrier":
                lines.append(f"{tab}yield {op.attrs['id']}")
            elif op.kind in ("ld", "st"):
                space, address = op.attrs["space"], f"{args[0]} + {op.attrs['offset']}"
                if op.kind == "ld":
                    call = f"{out} = run.load_{space}(tid, {address}, {op.line}, {op.out.dtype!r})"
                    off = f"{out} = {args[2]}"
                else:
                    call, off = f"run.store_{space}(tid, {address}, {op.line}, {args[1]}, {op.attrs['type']!r})", "pass"
                if op.args[-1 if op.kind == "st" else 1] is None:
                    lines.append(tab + call)
                else:
                    on = args[2] if op.kind == "st" else args[1]
                    lines.extend([f"{tab}if {on}: {call}", f"{tab}else: {off}"])
                lines.append(f"{tab}if step: yield None")
            else:
                text = PYTHON[op.kind].format(*args, **op.attrs)
                if op.dtype == "f32" and op.kind in ("max", "min"):
                    text = "f" + text
                elif op.out.dtype[0] == "*":
                    text = f"{args[0]} + {args[1]} * 4"
                elif op.out.dtype in ("f32", "i32") and op.kind in ROUNDED:
                    text = f"{op.out.dtype}({text})"
                lines.append(f"{tab}{out} = {text}")

    params = "".join(f", {name(p)}" for p in function.params)
    write(function.body, "    ")
    return "\n".join([f"def thread(run, step, program, tid{params}):", *lines, "    if False: yield"])


class Race:
    """Two accesses to the same address by different threads, at least one a write, with no barrier between them."""

    def __init__(self, kind, space, address, first, second, programs=None):
        self.kind, self.space, self.address, self.programs = kind, space, address, programs
        self.first, self.second, self.count = first, second, 1  # each is (thread, "reads" or "writes", line)


class ThreadRun:
    """Thread IR, thread by thread, one program after the other."""

    def __init__(self, function, memory, scalars, grid, seed=None):
        """Without a seed all threads move at the same speed. With one, each thread runs to its next barrier alone,
        in an order that is shuffled at every barrier."""
        self.function, self.memory, self.seed = function, memory, seed
        self.races, self.harmless, self.problems = {}, {}, []
        self.written, self.read = {}, {}  # global address -> {program: (thread, "writes", line, value)}
        self.time, self.log = 0, []
        code = to_python(function)
        space = dict(f32=f32, i32=i32, div=div, exp=exp, log=log, fmax=fmax, fmin=fmin, NAN=NAN, inf=math.inf)
        exec(compile(code, f"<{function.name}>", "exec"), space)
        start = memory.addresses()
        params = [start[p.name] if p.name in start else scalars[p.name] for p in function.params]
        self.order = random.Random(seed)
        self.root = {}
        for z, y, x in itertools.product(*(range(n) for n in reversed(grid))):
            self.program, self.shared = (x, y, z)[: max(1, len(grid))], {}
            step = seed is None
            self.run([space["thread"](self, step, (x, y, z), t, *params) for t in range(function.attrs["threads"])])
        self.compare_programs()

    def run(self, threads):
        """Let every thread run to its next barrier, look for races, go on."""
        while True:
            active, arrived = list(enumerate(threads)), {}
            if self.seed is not None:
                self.order.shuffle(active)
            while active:
                self.time, still = self.time + 1, []
                for t, thread in active:
                    event = next(thread, "the end")
                    if event is None:
                        still.append((t, thread))
                    else:
                        arrived.setdefault(event, []).append(t)
                active = still
            self.compare_threads()
            if len(arrived) > 1:
                where = ", ".join(f"thread {ts[0]} at {_place(e)}" for e, ts in arrived.items())
                self.problems.append(f"Threads wait at different barriers: {where}. A real GPU would hang here.")
                return
            if "the end" in arrived:
                return

    # memory

    def load_shared(self, thread, address, line, dtype):
        self.log.append((("shared", address), thread, "reads", line, None, self.time))
        return self.shared.get(address, UNDEFINED.get(dtype, 0))

    def store_shared(self, thread, address, line, value, dtype):
        self.log.append((("shared", address), thread, "writes", line, value, self.time))
        self.shared[address] = value

    def global_cell(self, thread, address, line, what, value):
        cell = address // 4
        exists = 0 <= cell < len(self.memory.cells)
        if not exists or not self.memory.inside[cell]:
            self.memory.outside[line, what, ""] += 1
        self.log.append((("global", address), thread, what, line, value, self.time))
        seen = self.written if what == "writes" else self.read
        seen.setdefault(address, {}).setdefault(self.program, (thread, what, line, value))
        return cell if exists else None

    def load_global(self, thread, address, line, dtype):
        cell = self.global_cell(thread, address, line, "reads", None)
        return UNDEFINED[dtype] if cell is None else self.memory.views[dtype].item(cell)

    def store_global(self, thread, address, line, value, dtype):
        cell = self.global_cell(thread, address, line, "writes", value)
        if cell is not None:
            self.memory.views[dtype][cell] = value

    # races

    def compare_threads(self):
        """Every access since the last barrier: same address, two threads, at least one write."""
        written = {}
        for entry in self.log:
            if entry[2] == "writes":
                written.setdefault(entry[0], []).append(entry)
        for entry in self.log:
            for write in written.get(entry[0], ()):
                if write[1] != entry[1] and (entry[2] == "reads" or write[1] < entry[1]):
                    self.report(write, entry)
        self.log = []

    def report(self, write, entry, programs=None):
        first, second = (write, entry) if write[5] <= entry[5] else (entry, write)
        kind = f"{second[2][:-1]} after {first[2][:-1]}"
        same = entry[2] == "writes" and _same(write[4], entry[4])
        where = self.harmless if same else self.races
        key = kind, write[0][0], first[3], second[3], programs is None
        if key in where:
            where[key].count += 1
        else:
            where[key] = Race(kind, *write[0], first[1:4], second[1:4], programs)

    def compare_programs(self):
        """Two programs have no barrier between them at all, so they must never touch the same output cell."""
        for address, writers in self.written.items():
            (program, (thread, what, line, value)), *others = writers.items()
            write = ("global", address), thread, what, line, value, 0
            others += [(p, e) for p, e in self.read.get(address, {}).items() if p != program]
            for other, entry in others:
                self.report(write, (("global", address), *entry, 0), (program, other))


def _place(event):
    return event if isinstance(event, str) else f"barrier {event}"


def _same(a, b):
    return a == b or (a != a and b != b)
