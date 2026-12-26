"""A very small Triton. Python kernel in, PTX out, and a race check that needs no GPU.

    import tiny_triton as triton
    import tiny_triton.language as tl
"""

import ast
import copy
import functools
import inspect
import sys

import numpy as np

from . import language
from .frontend import Frontend
from .interp import MARKER, Memory, ThreadRun, kind_of, run_block
from .ir import CompileError, Printer, Source
from .lower import drop_barrier, lower
from .ptx import Ptx
from .runtime import run_gpu, start

__all__ = ["CompileError", "check", "cdiv", "explain", "jit", "language"]


def cdiv(x, y):
    """x / y, rounded up. The usual way to count programs."""
    return (x + y - 1) // y


class Compiled:
    """One kernel for one set of argument types, constexpr values and warps."""

    def __init__(self, kernel, kinds, num_warps):
        self.block = Frontend(kernel.tree, kernel.source, kernel.function.__globals__, kinds).function
        self.thread = lower(self.block, num_warps)
        roots = {k: {op.args[0].root for op in self.block.ops() if op.kind == k} for k in ("load", "store")}
        self.stored, self.outputs = roots["store"], roots["store"] - roots["load"]  # outputs are never read
        self.loaded = {}  # CUDA context -> the function on the GPU


class Kernel:
    """What @triton.jit returns. Run it with kernel[grid](arguments, num_warps=4)."""

    def __init__(self, function):
        functools.update_wrapper(self, function)
        lines, first = inspect.getsourcelines(function)
        self.function, self.source, self.cache = function, Source(inspect.getfile(function), lines, first), {}
        inside = lines[0][0].isspace()  # a kernel that is defined inside a function or a class
        tree = ast.parse("if 1:\n" * inside + "".join(lines)).body[0]
        self.tree = ast.increment_lineno(tree.body[0] if inside else tree, first - 1 - inside)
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
                what = f"`{name}` is a {type(value).__name__}. "
                raise CompileError(what + "Only arrays, ints and floats work, or mark it with tl.constexpr.")
        return kinds, arrays, scalars

    def compile(self, kinds, num_warps=4):
        key = repr(kinds), num_warps  # as text, because 1, 1.0 and True are equal in Python
        if key not in self.cache:
            self.cache[key] = Compiled(self, kinds, num_warps)
        return self.cache[key]

    def __getitem__(self, grid):
        def launch(*args, num_warps=4, **kwargs):
            kinds, arrays, scalars = self.bind(args, kwargs)
            compiled, axes = self.compile(kinds, num_warps), three_axes(grid)
            if all(isinstance(a, np.ndarray) for a in arrays.values()):
                memory = Memory(arrays)
                run_gpu(compiled, memory, scalars, axes)
                for name in compiled.stored:
                    arrays[name][...] = memory.array(name)
                return
            stream = None
            for name, tensor in arrays.items():
                if not getattr(tensor, "is_cuda", False) or not tensor.is_contiguous():
                    raise CompileError(f"`{name}` must be a contiguous torch tensor on the GPU, like all other arrays.")
                stream = sys.modules["torch"].cuda.current_stream(tensor.device).cuda_stream
            start(compiled, axes, {n: a.data_ptr() for n, a in arrays.items()}, scalars, stream)

        return launch


jit = Kernel


def three_axes(grid):
    grid = tuple(grid) if isinstance(grid, (tuple, list)) else (grid,)
    return grid + (1,) * (3 - len(grid))


def close(actual, wanted):
    """Which cells agree. exp(x) as 2^(x * log2(e)) can be off by about 4e-6 at the far end of its range, from
    rounding an exponent of up to 127. So the limit is 1e-5. Sums that cancel out get a bit on top: 1e-6 of the
    largest value, but never more than 4e-6 of a typical one. Cells that nobody writes hold a marker and don't count."""
    finite = np.abs(wanted[np.isfinite(wanted) & (wanted != wanted.dtype.type(MARKER[kind_of(wanted)]))])
    slack = min(1e-6 * finite.max(), 4e-6 * np.median(finite)) if finite.size and wanted.dtype == np.float32 else 0
    return np.isclose(actual, wanted, rtol=1e-5 if wanted.dtype == np.float32 else 0, atol=slack, equal_nan=True)


class Report:
    """The result of a check. `failed` names the checks that found something."""

    def __init__(self, source):
        self.source, self.messages, self.failed, self.notes, self.also = source, [], [], [], ""

    def add(self, check, label, *lines):
        self.failed += [check] if check not in self.failed else []
        self.messages.append("\n      ".join([f"{label:<4}  {lines[0]}", *lines[1:]]))

    def place(self, access):
        t, what, line = access
        text = self.source.text(line)
        return f"thread {t:<2} {what:<7}  {self.source.name}:{line:<4} {text if len(text) < 81 else text[:77] + '...'}"

    def __str__(self):
        return "\n".join((self.messages or ["PASS  output right, guard areas untouched" + self.also]) + self.notes)


def compare(report, memory, wanted, outputs, who):
    """The output check and the guard check, the same for every way to run a kernel."""
    for name, reference in wanted.items():
        actual = memory.array(name)
        reference = np.asarray(reference, actual.dtype).reshape(actual.shape)
        bad = ~close(actual, reference)
        if not bad.any():
            continue
        first = tuple(int(i) for i in np.argwhere(bad)[0])
        marker = actual.dtype.type(MARKER[kind_of(actual)])
        never = int((bad & (actual == marker)).sum()) if name in outputs else 0
        cell = f"{name}[{', '.join(map(str, first))}] is {actual[first]:.6g}, it should be {reference[first]:.6g}"
        cell += f". {never} of these cells were never written" if never else ""
        report.add("output", "FAIL", f"output wrong in {int(bad.sum())} of {bad.size} cells{who}", cell)
    for name, position, count in memory.damaged_guards():
        report.add("guards", "FAIL", f"wrote outside `{name}`: {count} cells, the first one at position {position}")
    for (line, what, _), count in memory.outside.items():
        place = f"{report.source.name}:{line}   {report.source.text(line)}"
        report.add("guards", "FAIL", f"{what} {count} cells that are outside of every array", place)


def check(kernel, grid, args, num_warps=4, expected=None, drop=None, gpu=False):
    """Run a kernel without a GPU and look for wrong output, damaged guard areas and races.

    args: name -> numpy array or number. expected: name -> what an array should hold afterwards. Without it the
    reference is only the Block IR, which finds compiler bugs but not a mistake in the kernel itself.
    drop: leave out one barrier, counted from 0, to see what happens.
    gpu: run the PTX on a real GPU instead of the Thread IR here. Checks the output and the guard areas, not races.
    """
    kinds, arrays, scalars = kernel.bind((), args)
    compiled = kernel.compile(kinds, num_warps)
    if drop is not None:
        compiled = copy.copy(compiled)
        compiled.thread, compiled.loaded = drop_barrier(compiled.thread, drop), {}
    grid, report = three_axes(grid), Report(kernel.source)
    reference = Memory(arrays, compiled.outputs)
    run_block(compiled.block, reference, scalars, grid)
    wanted = {name: reference.array(name) for name in arrays} | (expected or {})
    memory = Memory(arrays, compiled.outputs)
    if gpu:
        run_gpu(compiled, memory, scalars, grid)
        memory.outside = reference.outside  # the GPU can't tell us, but the Block IR knows
        compare(report, memory, wanted, compiled.outputs, " on the GPU")
        return report
    run = ThreadRun(compiled.thread, memory, scalars, grid)
    compare(report, memory, wanted, compiled.outputs, "")
    for problem in run.problems:
        report.add("barriers", "FAIL", problem)
    for race in run.races.values():
        where = f"{race.space} memory, byte {race.address}"
        if race.space == "global":
            name = memory.closest(race.address // 4)
            where = f"`{name}`, byte {race.address - memory.addresses()[name]}"
        why = "no barrier between them."
        if race.programs:
            why = "programs {} and {}. Nothing keeps two programs in order.".format(*race.programs)
        end = "" if "output" in report.failed else " The output is still right here, so an output test can miss this."
        places = report.place(race.first), report.place(race.second)
        report.add("races", "RACE", f"{race.kind} in {where}", *places, why + end)
    if not report.failed:  # once more in a shuffled order: does the result depend on it?
        memory = Memory(arrays, compiled.outputs)
        ThreadRun(compiled.thread, memory, scalars, grid, seed=0)
        compare(report, memory, wanted, compiled.outputs, " when the threads run in a different order")
        report.also = ", 0 races"
    if run.harmless:
        report.notes.append(f"note  {len(run.harmless)} harmless: threads write the same value to the same place")
    return report


def explain(kernel, args, num_warps=4, limit=4):
    """Each line of the kernel with the Block IR, Thread IR and PTX it turns into, `limit` lines of each."""
    compiled = kernel.compile(kernel.bind((), args)[0], num_warps)
    stages = {stage: list(Printer(getattr(compiled, stage)).lines()) for stage in ("block", "thread")}
    stages["ptx"] = Ptx(compiled.thread).lines
    out = []
    for number, python in enumerate(kernel.source.lines, kernel.source.first):
        out.append(f"{number:>4}  {python.rstrip()}")
        for stage, lines in stages.items():
            mine = [text.strip() for text, line in lines if line == number and text]
            out += [f"        {stage:<7} {text}" for text in mine[:limit]]
            if limit and len(mine) > limit:
                out.append(f"        {stage:<7} ... {len(mine) - limit} more")
    return "\n".join(out)
