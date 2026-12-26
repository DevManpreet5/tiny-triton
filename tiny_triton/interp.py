"""Runs kernels on a laptop: Block IR in numpy, Thread IR thread by thread, and the race detector.

All arrays of a run live in one `Memory` with guard areas around them. The GPU run uses the same layout.
"""

import ctypes
import functools
import itertools
import math
import random
from collections import Counter
from types import SimpleNamespace

import numpy as np

from .ir import Value
from .lower import UNDEFINED

GUARD = 8192  # cells of 4 bytes on both sides of every array, so 32 KB
GUARD_VALUE = 0xDEADBEEF
MARKER = {"f32": -1.2345678e30, "i32": -1234567890}  # fills outputs before a run, to find cells never written
NUMPY = {"f32": np.float32, "i32": np.int32}


def kind_of(array):
    return "f32" if array.dtype == np.float32 else "i32"


class Memory:
    """Every array of one run in a row, each between two guard areas."""

    def __init__(self, arrays, outputs=()):
        self.arrays, self.start, position, known = arrays, {}, GUARD, {}
        for name, array in arrays.items():  # one array under two names gets one place
            self.start[name] = known.setdefault((array.ctypes.data, array.size), position)
            position = max(position, self.start[name] + array.size + GUARD)
        self.cells = np.full(position, GUARD_VALUE, np.uint32)
        self.views = {"f32": self.cells.view(np.float32), "i32": self.cells.view(np.int32)}
        self.outside = Counter()  # (line, "reads" or "writes", array) -> how many cells
        for name in sorted(arrays, key=lambda n: n not in outputs):
            array, kind = arrays[name], kind_of(arrays[name])
            self.views[kind][self.place(name)] = MARKER[kind] if name in outputs else array.reshape(-1)

    def place(self, name):
        return slice(self.start[name], self.start[name] + self.arrays[name].size)

    def addresses(self):
        """The address in bytes that a kernel gets for each array."""
        return {name: start * 4 for name, start in self.start.items()}

    def array(self, name):
        like = self.arrays[name]
        return self.views[kind_of(like)][self.place(name)].reshape(like.shape).copy()

    def closest(self, cell):
        return min(self.start, key=lambda n: max(self.place(n).start - cell, cell - self.place(n).stop + 1))

    def damaged_guards(self):
        """(array, position of the first changed cell, counted from the start of the array, number of cells)"""
        changed, found = self.cells != GUARD_VALUE, {}
        for name in self.arrays:
            changed[self.place(name)] = False
        for cell in np.flatnonzero(changed).tolist():
            name = self.closest(cell)
            found.setdefault(name, []).append(cell - self.start[name])
        return [(name, cells[0], len(cells)) for name, cells in found.items()]

    def reach(self, cells, line, what, root):
        """Which of these cells exist at all. Remembers the ones that are not inside their own array."""
        place = self.place(root)
        good = (cells >= place.start) & (cells < place.stop)
        if not np.all(good):
            self.outside[line, what, root] += int(np.sum(~np.asarray(good)))
        return (cells >= 0) & (cells < len(self.cells))


# How numpy does each op that works element by element. `max` and `min` ignore NaN, like tl.maximum and PTX.
ELEMENTWISE = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
    "max": lambda a, b: np.where((a == 0) & (b == 0), a + b, np.fmax(a, b)),  # 0.0 is larger than -0.0, as in PTX
    "min": lambda a, b: np.where((a == 0) & (b == 0), -(-a - b), np.fmin(a, b)),
    "and": np.bitwise_and, "neg": np.negative, "abs": np.abs, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
    "select": np.where, "lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal,
    "eq": np.equal, "ne": np.not_equal,
}  # fmt: skip


def numpy_reduce(shape, dtype, attrs, x):
    if attrs["how"] == "max":
        parts = x.reshape(-1) if attrs["axis"] is None else np.moveaxis(x, attrs["axis"], 0)
        return functools.reduce(ELEMENTWISE["max"], parts)
    wide = np.float64 if dtype == np.float32 else np.int64  # round only once, to be as exact as possible
    return np.sum(x, axis=attrs["axis"], dtype=wide).astype(dtype)


# The other ops: (shape of the result, its type, attrs of the op, arguments) -> result.
WHOLE_TILE = {
    "arange": lambda shape, dtype, attrs: np.arange(shape[0], dtype=dtype) + dtype(attrs["start"]),
    "full": lambda shape, dtype, attrs, x: np.full(shape, x, dtype),
    "cast": lambda shape, dtype, attrs, x: np.asarray(x, dtype),
    "expand": lambda shape, dtype, attrs, x: np.reshape(x, shape),
    "broadcast": lambda shape, dtype, attrs, x: np.broadcast_to(x, shape),
    "dot": lambda shape, dtype, attrs, a, b: (a.astype(np.float64) @ b.astype(np.float64)).astype(dtype),
    "reduce": numpy_reduce,
}


@np.errstate(all="ignore")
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
        if kind == "program_id":
            result = np.int32(program[attrs["axis"]])
        elif kind in WHOLE_TILE:
            result = WHOLE_TILE[kind](op.out.shape, NUMPY.get(op.out.dtype), attrs, *args)
        elif op.out.dtype[0] == "*":
            result = np.asarray(args[0], np.int64) + np.asarray(args[1], np.int64) * 4
        else:
            typed = NUMPY.get(op.dtype, bool)
            result = ELEMENTWISE[kind](*[a if isinstance(x, Value) else typed(a) for x, a in zip(op.args, args)])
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
    return b if a != a or b > a else a + b if a == b == 0 else a  # 0.0 is larger than -0.0, as in PTX


def fmin(a, b):
    return b if a != a or b < a else -(-a - b) if a == b == 0 else a


PYTHON = {
    "add": "{0} + {1}", "sub": "{0} - {1}", "mul": "{0} * {1}", "div": "div({0}, {1})", "neg": "-{0}",
    "abs": "abs({0})", "exp": "exp({0})", "log": "log({0})", "sqrt": "({0} ** 0.5 if {0} >= 0 else NAN)",
    "fma": "{0} * {1} + {2}",
    "max": "max({0}, {1})", "min": "min({0}, {1})", "and": "{0} & {1}", "shr": "{0} >> {1}", "cast": "{0}",
    "select": "{1} if {0} else {2}", "lt": "{0} < {1}", "le": "{0} <= {1}", "gt": "{0} > {1}", "ge": "{0} >= {1}",
    "eq": "{0} == {1}", "ne": "{0} != {1}", "tid": "tid", "smem": "0", "ctaid": "program[{axis}]",
}  # fmt: skip
# Python computes these with more bits than the GPU, so the result has to be rounded.
ROUNDED = {"add", "sub", "mul", "div", "neg", "abs", "exp", "log", "sqrt", "fma", "cast"}


def to_python(function):
    """The source of a generator that runs one thread. It yields the barrier's name when it gets there. With `step` on,
    it also yields None after every memory access, so that all threads can move at the same speed."""
    names, lines = {}, []

    def name(x):
        if isinstance(x, Value):
            return names.setdefault(x, f"r{len(names)}")
        return "NAN" if x != x else repr(f32(x) if isinstance(x, float) else x)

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
                lines.append(f"{tab}yield 'barrier {op.attrs['id']}'")
            elif op.kind in ("ld", "st"):
                where = f"{op.attrs['space']}(tid, {args[0]} + {op.attrs['offset']}, {op.line}"
                where += f", {op.attrs['root']!r}" if op.attrs["space"] == "global" else ""
                if op.kind == "ld":
                    on, call, off = args[1], f"{out} = run.load_{where}, {op.out.dtype!r})", f"{out} = {args[2]}"
                else:
                    on, call, off = args[2], f"run.store_{where}, {args[1]}, {op.attrs['type']!r})", "pass"
                lines.extend([tab + call] if on == "None" else [f"{tab}if {on}: {call}", f"{tab}else: {off}"])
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
        space = globals() | {"inf": math.inf}
        exec(compile(code, f"<{function.name}>", "exec"), space)
        start = memory.addresses()
        params = [start[p.name] if p.name in start else scalars[p.name] for p in function.params]
        self.order = random.Random(seed)
        for z, y, x in itertools.product(*(range(n) for n in reversed(grid))):
            self.program, self.shared, count = (x, y, z), {}, function.attrs["threads"]
            self.run([space["thread"](self, seed is None, self.program, t, *params) for t in range(count)])
        self.compare_programs()

    def run(self, threads):
        """Let every thread run to its next barrier, look for races, go on."""
        arrived = {}
        while "the end" not in arrived:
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
                where = ", ".join(f"thread {ts[0]} at {e}" for e, ts in arrived.items())
                self.problems.append(f"Threads wait at different barriers: {where}. On a GPU this is undefined.")
                return

    # memory

    def load_shared(self, thread, address, line, dtype):
        self.log.append((("shared", address), thread, "reads", line, None, self.time))
        return self.shared.get(address, UNDEFINED.get(dtype, 0))

    def store_shared(self, thread, address, line, value, dtype):
        self.log.append((("shared", address), thread, "writes", line, value, self.time))
        self.shared[address] = value

    def global_cell(self, thread, address, line, what, value, root):
        cell = address // 4
        exists = self.memory.reach(cell, line, what, root)
        self.log.append((("global", address), thread, what, line, value, self.time))
        seen = self.written if what == "writes" else self.read
        seen.setdefault(address, {})[self.program] = thread, what, line, value
        return cell if exists else None

    def load_global(self, thread, address, line, root, dtype):
        cell = self.global_cell(thread, address, line, "reads", None, root)
        return UNDEFINED[dtype] if cell is None else self.memory.views[dtype].item(cell)

    def store_global(self, thread, address, line, root, value, dtype):
        cell = self.global_cell(thread, address, line, "writes", value, root)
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
        a, b = write[4], entry[4]
        same = entry[2] == "writes" and (a == b or (a != a and b != b))  # two NaN are the same too
        where = self.harmless if same else self.races
        key = kind, write[0][0], first[3], second[3], programs is None
        if key in where:
            where[key].count += 1
        else:
            space, address = write[0]
            two = dict(first=first[1:4], second=second[1:4])  # each is (thread, "reads" or "writes", line)
            where[key] = SimpleNamespace(kind=kind, space=space, address=address, programs=programs, count=1, **two)

    def compare_programs(self):
        """Two programs have no barrier between them at all, so they must never touch the same output cell."""
        for address, writers in self.written.items():
            everyone, cell = [*writers.items(), *self.read.get(address, {}).items()], ("global", address)
            for program, write in list(writers.items())[:2]:  # any access is from another program than one of the two
                for other, entry in everyone:
                    if other != program:
                        self.report((cell, *write, 0), (cell, *entry, 0), (program, other))
