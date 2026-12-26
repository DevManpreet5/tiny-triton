"""The `tl` names. They only mean something inside a kernel, where the frontend reads them.

The signatures follow triton.language, so the same kernel file runs under real Triton.
"""


class constexpr:
    """Marks an argument that is known at compile time."""


class dtype:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


float32, int32 = dtype("f32"), dtype("i32")


def _inside(name, *params):
    """A stand-in for one `tl` function. `params` are its argument names, optional ones as (name, default)."""

    def stub(*args, **kwargs):
        raise RuntimeError(f"tl.{name} only works inside a function with @triton.jit")

    stub.__name__, stub.params = name, params
    return stub


program_id = _inside("program_id", "axis")
arange = _inside("arange", "start", "end")
load = _inside("load", "pointer", ("mask", None), ("other", None))
store = _inside("store", "pointer", "value", ("mask", None))
zeros = _inside("zeros", "shape", "dtype")
full = _inside("full", "shape", "value", "dtype")
exp, log, sqrt, abs = (_inside(name, "x") for name in ("exp", "log", "sqrt", "abs"))
maximum, minimum = (_inside(name, "x", "y") for name in ("maximum", "minimum"))
where = _inside("where", "condition", "x", "y")
sum, max = (_inside(name, "input", ("axis", None)) for name in ("sum", "max"))
dot = _inside("dot", "input", "other")
