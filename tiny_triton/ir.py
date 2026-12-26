"""Both IRs. Block IR and Thread IR share the same Value, Op and printer.

In Block IR a value is a whole tile. In Thread IR it is one register of one thread, so its shape is ().
Every op keeps the line of the Python statement it came from.
"""

import pathlib
from dataclasses import dataclass, field

SIZE = {"f32": 4, "i32": 4, "*f32": 8, "*i32": 8}  # bytes. A type that starts with * is a pointer.

COMPARISONS = ("lt", "le", "gt", "ge", "eq", "ne")


class CompileError(Exception):
    """Something in the kernel is wrong or unsupported. Shows the source line."""

    def __init__(self, message, source=None, line=None):
        where = f"{source.name}:{line}   {source.text(line)}\n  " if source and line else ""
        super().__init__(where + message)


class Source:
    """The file a kernel was written in."""

    def __init__(self, path, lines, first=1):
        self.name = pathlib.Path(path).name
        self.lines, self.first = lines, first

    def text(self, line):
        index = line - self.first
        return self.lines[index].strip() if 0 <= index < len(self.lines) else ""


@dataclass(eq=False)
class Value:
    dtype: str
    shape: tuple = ()
    name: str = ""
    root: str = ""  # for pointers: the kernel argument it points into


@dataclass(eq=False)
class Op:
    kind: str
    args: list  # Values, Python numbers, or None for something optional
    out: Value | None = None
    line: int = 0
    attrs: dict = field(default_factory=dict)
    body: list = field(default_factory=list)  # only for loops

    @property
    def dtype(self):
        """The type the op works on. A comparison returns i1 but works on the type of its inputs."""
        if self.kind in COMPARISONS:
            return next(a.dtype for a in self.args if isinstance(a, Value))
        return self.out.dtype


@dataclass(eq=False)
class Function:
    name: str
    params: list  # Values, one for each argument that is not a constexpr
    source: Source
    body: list = field(default_factory=list)
    attrs: dict = field(default_factory=dict)

    def ops(self, body=None):
        """Every op, loops first and then what is inside them."""
        for op in self.body if body is None else body:
            yield op
            yield from self.ops(op.body)


def type_name(value):
    return value.dtype + (f"[{','.join(map(str, value.shape))}]" if value.shape else "")


class Printer:
    """Turns ops into text, one line each. Values get short names that are unique in the function."""

    def __init__(self, function):
        self.function, self.names, self.used = function, {}, {}

    def name(self, value):
        if value is None or not isinstance(value, Value):
            return str(value)
        if value not in self.names:
            base = value.name or ("p" if value.dtype[0] == "*" else value.dtype[0])
            count = self.used[base] = self.used.get(base, -1) + 1
            self.names[value] = f"%{base}.{count}" if count or not value.name else f"%{base}"
        return self.names[value]

    def lines(self, body=None, depth=1):
        """(depth, text, source line) for each op."""
        for op in self.function.body if body is None else body:
            if op.kind == "for":
                carried = ", ".join(
                    f"{self.name(phi)} = {self.name(init)}" for phi, init in zip(op.attrs["phis"], op.args[3:])
                )
                low, high, step = map(self.name, op.args[:3])
                head = f"for {self.name(op.attrs['index'])} = {low} to {high} step {step}"
                yield depth, head + (f", carry {carried}" if carried else "") + " {", op.line
                yield from self.lines(op.body, depth + 1)
                yields = ", ".join(map(self.name, op.attrs["yields"]))
                yield depth, "}" + (f" next {yields}" if yields else ""), op.line
                continue
            args = ", ".join(self.name(a) for a in op.args)
            extra = "".join(f" {k}={v}" for k, v in op.attrs.items())
            left = f"{self.name(op.out)}: {type_name(op.out)} = " if op.out else ""
            yield depth, f"{left}{op.kind}{extra} {args}".rstrip(), op.line

    def text(self):
        params = ", ".join(f"{self.name(p)}: {type_name(p)}" for p in self.function.params)
        extra = "".join(f" {k}={v}" for k, v in self.function.attrs.items() if isinstance(v, int))
        out = [f"{self.function.name}({params}){extra} {{"]
        for depth, text, line in self.lines():
            out.append(f"{'  ' * depth + text:<78} ; line {line}")
        return "\n".join([*out, "}"])
