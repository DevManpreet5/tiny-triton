import importlib.util
import itertools
import pathlib
import sys

import numpy as np

import tiny_triton as triton
from tiny_triton.interp import Memory, ThreadRun, run_block

EXAMPLES = pathlib.Path(__file__).resolve().parent.parent / "examples"
_number = itertools.count()


def example(name, tmp_path=None, **changes):
    """Import examples/<name>.py. `changes` is a list of (old, new) edits that plant a bug first."""
    path, edits = EXAMPLES / f"{name}.py", changes.get("edits", ())
    module_name = f"example_{name}_{next(_number)}"
    if edits:
        text = path.read_text()
        for old, new in edits:
            assert text.count(old) == 1, f"{old!r} is in {name}.py {text.count(old)} times"
            text = text.replace(old, new)
        path = tmp_path / f"{name}.py"
        path.write_text(text)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def run(kernel, grid, args, num_warps=4, how="block", seed=None):
    """Run a kernel in one of the two interpreters and return its arrays."""
    kinds, arrays, scalars = kernel.bind((), args)
    compiled = kernel.compile(kinds, num_warps)
    memory = Memory(arrays, compiled.outputs)
    if how == "block":
        run_block(compiled.block, memory, scalars, triton.three_axes(grid))
    else:
        thread_run = ThreadRun(compiled.thread, memory, scalars, triton.three_axes(grid), seed)
        assert not thread_run.races and not thread_run.problems
    assert not memory.damaged_guards() and not memory.outside
    return {name: memory.array(name) for name in arrays}


def floats(*shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def ints(*shape, seed=0, high=1000):
    return np.random.default_rng(seed).integers(-high, high, size=shape).astype(np.int32)
