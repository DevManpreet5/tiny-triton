"""A very small Triton. Python kernel in, PTX out, and a race check that needs no GPU.

    import tiny_triton as triton
    import tiny_triton.language as tl
"""

import ast
import functools
import inspect
import textwrap

import numpy as np

from . import language
from .frontend import Frontend
from .interp import MARKER, Memory, ThreadRun, run_block
from .ir import CompileError, Printer, Source
from .lower import drop_barrier, lower

__all__ = ["CompileError", "check", "cdiv", "jit", "language"]


def cdiv(x, y):
    """x / y, rounded up. The usual way to count programs."""
    return (x + y - 1) // y


class Compiled:
    """One kernel for one set of argument types, constexpr values and warps."""

    def __init__(self, kernel, kinds, num_warps):
        self.block = Frontend(kernel.tree, kernel.source, kernel.function.__globals__, kinds).function
        self.thread = lower(self.block, num_warps)
        roots = {k: {op.args[0].root for op in self.block.ops() if op.kind == k} for k in ("load", "store")}
        self.outputs = roots["store"] - roots["load"]  # only written, never read


class Kernel:
    """What @triton.jit returns. Run it with kernel[grid](arguments, num_warps=4)."""

    def __init__(self, function):
        functools.update_wrapper(self, function)
        lines, first = inspect.getsourcelines(function)
        self.function, self.source, self.cache = function, Source(inspect.getfile(function), lines, first), {}
        tree = ast.parse(textwrap.dedent("".join(lines)))
        self.tree = ast.increment_lineno(tree, first - 1).body[0]
        self.signature = inspect.signature(function)

    def bind(self, args, kwargs):
        """Sort the arguments: (what the compiler needs to know, arrays, scalars)."""
        kinds, arrays, scalars = {}, {}, {}
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        for name, value in bound.arguments.items():
            if self.signature.parameters[name].annotation in (language.constexpr, "tl.constexpr"):
                kinds[name] = ("const", value)
            elif hasattr(value, "dtype") and getattr(value, "shape", ()) != ():
                dtype = str(value.dtype).removeprefix("torch.")
                if dtype not in ("float32", "int32"):
                    raise CompileError(f"`{name}` holds {dtype}. Only float32 and int32 arrays are supported.")
                kinds[name], arrays[name] = "*" + dtype[0] + "32", value
            elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                if not -(2**31) <= value < 2**31:
                    raise CompileError(f"`{name}` is {value}, which does not fit in 32 bits.")
                kinds[name], scalars[name] = "i32", int(value)
            elif isinstance(value, (float, np.floating)):
                kinds[name], scalars[name] = "f32", float(np.float32(value))
            else:
                raise CompileError(
                    f"`{name}` is a {type(value).__name__}. Arguments can be arrays, ints and floats. "
                    "Anything else has to be marked with tl.constexpr."
                )
        return kinds, arrays, scalars

    def compile(self, kinds, num_warps=4):
        key = tuple(kinds.items()), num_warps
        if key not in self.cache:
            self.cache[key] = Compiled(self, kinds, num_warps)
        return self.cache[key]


def jit(function):
    """Mark a function as a kernel."""
    return Kernel(function)


def three_axes(grid):
    grid = grid if isinstance(grid, tuple) else (grid,)
    return grid + (1,) * (3 - len(grid))


def close(actual, wanted):
    """Which cells agree. exp(x) as 2^(x * log2(e)) can be off by 8.3e-6 at the far end of its range: the exponent
    goes up to 127 and carries a relative error of up to 2^-23.4. So the limit is 1e-5. Sums that cancel out get
    1e-6 of the largest value on top."""
    finite = np.abs(wanted[np.isfinite(wanted)])
    slack = 1e-6 * float(finite.max()) if finite.size and wanted.dtype == np.float32 else 0
    return np.isclose(actual, wanted, rtol=1e-5 if wanted.dtype == np.float32 else 0, atol=slack, equal_nan=True)


class Report:
    """The result of a check. `failed` names the checks that found something."""

    def __init__(self, source):
        self.source, self.messages, self.failed, self.notes = source, [], [], []

    def add(self, check, label, *lines):
        if check not in self.failed:
            self.failed.append(check)
        self.messages.append("\n      ".join([f"{label:<4}  {lines[0]}", *lines[1:]]))

    def place(self, access):
        thread, what, line = access
        return f"thread {thread:<2} {what:<7}  {self.source.name}:{line:<4} {self.source.text(line)}"

    def __str__(self):
        text = self.messages or ["PASS  output right, guard areas untouched, 0 races"]
        return "\n".join(text + self.notes)


def compare(report, memory, wanted, outputs, who):
    """The output check and the guard check, the same for every way to run a kernel."""
    for name, reference in wanted.items():
        actual = memory.array(name)
        reference = np.asarray(reference, actual.dtype).reshape(actual.shape)
        bad = ~close(actual, reference)
        if not bad.any():
            continue
        first = tuple(int(i) for i in np.argwhere(bad)[0])
        marker = np.asarray(MARKER["f32" if actual.dtype == np.float32 else "i32"], actual.dtype)
        never = int((bad & (actual == marker)).sum()) if name in outputs else 0
        report.add(
            "output",
            "FAIL",
            f"output wrong in {int(bad.sum())} of {bad.size} cells{who}",
            f"{name}[{', '.join(map(str, first))}] is {actual[first]:.6g}, it should be {reference[first]:.6g}",
            *([f"{never} of these cells were never written"] if never else []),
        )
    for name, position, count in memory.damaged_guards():
        report.add("guards", "FAIL", f"wrote outside `{name}`: {count} cells, the first one at position {position}")
    for (line, what, _), count in memory.outside.items():
        place = f"{report.source.name}:{line}   {report.source.text(line)}"
        report.add("guards", "FAIL", f"{what} {count} cells that are outside of every array", place)


def check(kernel, grid, args, num_warps=4, expected=None, drop=None):
    """Run a kernel without a GPU and look for wrong output, damaged guard areas and races.

    args: name -> numpy array or number. expected: name -> what an array should hold afterwards. Without it the
    reference is only the Block IR, which finds compiler bugs but not a mistake in the kernel itself.
    drop: leave out one barrier, counted from 0, to see what happens.
    """
    kinds, arrays, scalars = kernel.bind((), args)
    compiled = kernel.compile(kinds, num_warps)
    thread = compiled.thread if drop is None else drop_barrier(compiled.thread, drop)
    grid, report = three_axes(grid), Report(kernel.source)
    reference = Memory(arrays, compiled.outputs)
    run_block(compiled.block, reference, scalars, grid)
    wanted = {name: reference.array(name) for name in arrays} | (expected or {})
    memory = Memory(arrays, compiled.outputs)
    run = ThreadRun(thread, memory, scalars, grid)
    compare(report, memory, wanted, compiled.outputs, "")
    for problem in run.problems:
        report.add("barriers", "FAIL", problem)
    right = "output" not in report.failed
    for race in run.races.values():
        where = f"{race.space} memory, byte {race.address}"
        if race.space == "global":
            name = next((n for n, a in reversed(memory.addresses().items()) if a <= race.address), "?")
            where = f"`{name}`, byte {race.address - memory.addresses().get(name, 0)}"
        why = "no barrier between them."
        if race.programs:
            why = "programs {} and {}. Nothing keeps two programs in order.".format(*race.programs)
        ending = " The output is still right, so an output test would miss this." if right else ""
        places = report.place(race.first), report.place(race.second)
        report.add("races", "RACE", f"{race.kind} in {where}", *places, why + ending)
    if not report.failed:  # once more in a shuffled order: does the result depend on it?
        memory = Memory(arrays, compiled.outputs)
        ThreadRun(thread, memory, scalars, grid, seed=0)
        compare(report, memory, wanted, compiled.outputs, " when the threads run in a different order")
    if run.harmless:
        report.notes.append(f"note  {len(run.harmless)} harmless: threads write the same value to the same place")
    return report


def show(function):
    return Printer(function).text()
