"""Python ast -> Block IR.

The frontend walks the kernel once, like an interpreter. A name holds either a plain Python value (constexpr
arguments, literals and everything computed from them) or an ir.Value. Work on plain values happens right here,
so `if` on a constexpr picks one branch and leaves no trace in the IR.
"""

import ast
import operator

import numpy as np

from . import language as tl
from .ir import CompileError, Function, Op, Value

BINARY = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.BitAnd: "and"}
COMPARE = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq", ast.NotEq: "ne"}
PYTHON = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.BitAnd: operator.and_,
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq,
    ast.NotEq: operator.ne, ast.USub: operator.neg, ast.Not: operator.not_, ast.UAdd: operator.pos,
}  # fmt: skip
UNARY = {"exp", "log", "sqrt", "abs"}


def power_of_two(n):
    return isinstance(n, int) and n > 0 and n & (n - 1) == 0


def assigned_names(body):
    """Names that a loop body writes to, in order."""
    names = [n.id for s in body for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
    return list(dict.fromkeys(names))


class Frontend:
    def __init__(self, tree, source, module_names, arguments):
        """arguments: name -> a type such as "*f32" or "i32", or ("const", value) for a constexpr."""
        self.source, self.globals = source, module_names
        self.env, self.line, params = {}, tree.lineno, []
        for name, kind in arguments.items():
            if isinstance(kind, tuple):
                self.env[name] = kind[1]
            else:
                self.env[name] = Value(kind, (), name, name if kind[0] == "*" else "")
                params.append(self.env[name])
        self.function = Function(tree.name, params, source)
        self.body = self.function.body
        self.statements(tree.body)

    def fail(self, message):
        raise CompileError(message, self.source, self.line)

    def emit(self, kind, args, dtype=None, shape=(), root="", **attrs):
        out = Value(dtype, tuple(shape), root=root) if dtype else None
        self.body.append(Op(kind, list(args), out, self.line, attrs))
        return out

    # statements

    def statements(self, body):
        for node in body:
            self.line = node.lineno
            method = getattr(self, "do_" + type(node).__name__, None)
            if method is None:
                self.fail(f"`{type(node).__name__.lower()}` is not supported inside a kernel.")
            method(node)

    def do_Pass(self, node):
        pass

    def do_Expr(self, node):
        if not isinstance(node.value, ast.Constant):  # a docstring
            self.expr(node.value)

    def do_Return(self, node):
        if node.value is not None or self.body is not self.function.body:
            self.fail("A kernel can't return a value or return early. Write results with tl.store.")

    def do_Assign(self, node):
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            self.fail("Only `name = value` works here. Assign one name at a time.")
        self.assign(node.targets[0].id, self.expr(node.value))

    def do_AugAssign(self, node):
        if not isinstance(node.target, ast.Name):
            self.fail("Only `name += value` works here.")
        name = node.target.id
        self.assign(name, self.binary(type(node.op), self.lookup(name), self.expr(node.value)))

    def assign(self, name, value):
        if isinstance(value, Value) and not value.name:
            value.name = name
        self.env[name] = value

    def do_If(self, node):
        test = self.expr(node.test)
        if isinstance(test, Value):
            self.fail("`if` needs a value known at compile time. Use tl.where, or a mask on the load or store.")
        self.statements(node.body if test else node.orelse)

    def do_For(self, node):
        call, line = node.iter, node.lineno
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "range"):
            self.fail("Only `for name in range(...)` is supported.")
        if not isinstance(node.target, ast.Name) or node.orelse or call.keywords or len(call.args) not in (1, 2, 3):
            self.fail("Only a plain `for name in range(start, end, step)` without `else` is supported.")
        bounds = [self.expr(a) for a in call.args]
        low, high, step = ([0, *bounds, 1] if len(bounds) == 1 else [*bounds, 1])[:3]
        for bound in (low, high, step):
            if not (type(bound) is int or isinstance(bound, Value) and (bound.dtype, bound.shape) == ("i32", ())):
                self.fail("The limits of range must be int scalars.")
        if not isinstance(step, int) or step <= 0:
            self.fail("The step of range must be a positive number known at compile time.")
        # A name that exists before the loop and is written inside it is carried from round to round.
        names = [n for n in assigned_names(node.body) if n in self.env and n != node.target.id]
        inits = [self.as_value(self.env[n], n) for n in names]
        phis = [Value(v.dtype, v.shape, n, v.root) for n, v in zip(names, inits)]
        index = Value("i32", (), node.target.id)
        outer, before, self.body = self.body, dict(self.env), []
        self.env.update(zip(names, phis))
        self.env[node.target.id] = index
        self.statements(node.body)
        self.line, yields = line, [self.as_value(self.env[n], n) for n in names]
        for name, phi, new in zip(names, phis, yields):
            if (phi.dtype, phi.shape, phi.root) != (new.dtype, new.shape, new.root):
                self.fail(
                    f"`{name}` starts the loop as {phi.dtype}{list(phi.shape)} and ends a round as "
                    f"{new.dtype}{list(new.shape)}. Start it with the right type and shape, for example tl.zeros."
                )
        attrs = dict(index=index, phis=phis, yields=yields)
        outer.append(Op("for", [low, high, step, *inits], None, line, attrs, self.body))
        self.body, self.env = outer, before
        self.env.update(zip(names, phis))  # after the loop a phi holds the value of the last round
        self.env.pop(node.target.id, None)

    # expressions

    def expr(self, node):
        method = getattr(self, "on_" + type(node).__name__, None)
        if method is None:
            self.fail(f"`{ast.unparse(node)}` is not supported inside a kernel.")
        try:
            return method(node)
        except (TypeError, ZeroDivisionError, IndexError, KeyError) as error:  # from work on plain Python values
            self.fail(f"Can't work out `{ast.unparse(node)}`: {error}.")

    def on_Constant(self, node):
        return node.value

    def on_Tuple(self, node):
        return tuple(self.expr(e) for e in node.elts)

    on_List = on_Tuple

    def on_Name(self, node):
        return self.lookup(node.id)

    def lookup(self, name):
        if name in self.env:
            return self.env[name]
        value = self.globals.get(name)
        if value is tl or getattr(value, "__module__", None) == tl.__name__:
            return value
        if name in self.globals:
            self.fail(f"`{name}` is a global. Pass it to the kernel as a tl.constexpr argument.")
        self.fail(f"`{name}` is not known here. A name first set inside a loop does not exist after it.")

    def on_Attribute(self, node):
        if isinstance(node.value, ast.Name) and self.lookup(node.value.id) is tl:
            if hasattr(tl, node.attr) and not node.attr.startswith("_"):
                return getattr(tl, node.attr)
            self.fail(f"tl.{node.attr} is not supported. See language.py for the names that are.")
        self.fail(f"`{ast.unparse(node)}` is not supported. Use the tl functions, not methods or attributes.")

    def on_UnaryOp(self, node):
        x = self.expr(node.operand)
        if not isinstance(x, Value):
            return PYTHON[type(node.op)](x)
        if not isinstance(node.op, ast.USub) or x.dtype not in ("f32", "i32"):
            self.fail(f"`{ast.unparse(node)}` is not supported on tiles. Turn the comparison around instead.")
        return self.emit("neg", [x], x.dtype, x.shape)

    def on_BinOp(self, node):
        return self.binary(type(node.op), self.expr(node.left), self.expr(node.right))

    def on_BoolOp(self, node):
        values = [self.expr(v) for v in node.values]
        if any(isinstance(v, Value) for v in values):
            self.fail("`and` and `or` don't work on tiles. Write (a) & (b).")
        return all(values) if isinstance(node.op, ast.And) else any(values)

    def on_Compare(self, node):
        if len(node.ops) != 1 or type(node.ops[0]) not in COMPARE:
            self.fail("Only one comparison at a time, with < <= > >= == !=.")
        kind = type(node.ops[0])
        a, b = self.expr(node.left), self.expr(node.comparators[0])
        if not isinstance(a, Value) and not isinstance(b, Value):
            return PYTHON[kind](a, b)
        a, b, _, shape = self.match(a, b)
        return self.emit(COMPARE[kind], [a, b], "i1", shape)

    def on_Subscript(self, node):
        x = self.expr(node.value)
        items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        full = [isinstance(i, ast.Slice) and not (i.lower or i.upper or i.step) for i in items]
        new = [isinstance(i, ast.Constant) and i.value is None for i in items]
        if not isinstance(x, Value):
            return x[self.expr(node.slice)]
        if not all(f or n for f, n in zip(full, new)) or sum(full) != len(x.shape) or not x.shape:
            self.fail("Only [:, None] and [None, :] work on tiles, to add an axis.")
        sizes = iter(x.shape)
        return self.expand(x, tuple(1 if n else next(sizes) for n in new))

    def on_Call(self, node):
        stub = self.expr(node.func)
        if not hasattr(stub, "params"):
            self.fail(f"`{ast.unparse(node.func)}` can't be called inside a kernel. Only tl functions can.")
        names = [p if isinstance(p, str) else p[0] for p in stub.params]
        values = {p[0]: p[1] for p in stub.params if not isinstance(p, str)}
        if len(node.args) > len(names):
            self.fail(f"tl.{stub.__name__} takes {', '.join(names)}.")
        values.update(zip(names, [self.expr(a) for a in node.args]))
        for keyword in node.keywords:
            if keyword.arg not in names:
                self.fail(f"tl.{stub.__name__} does not support `{keyword.arg}` here. It takes {', '.join(names)}.")
            values[keyword.arg] = self.expr(keyword.value)
        if missing := [n for n in names if n not in values]:
            self.fail(f"tl.{stub.__name__} needs {', '.join(missing)}.")
        if stub.__name__ in UNARY:
            return self.unary(stub.__name__, values["x"])
        return getattr(self, "tl_" + stub.__name__)(**values)

    # types and shapes

    def as_value(self, x, what="this value"):
        """Turn a Python number into a scalar in the IR."""
        if isinstance(x, Value):
            return x
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            self.fail(f"`{what}` must be a number or a tile here, not {x!r}.")
        return self.emit("full", [x], "f32" if isinstance(x, float) else "i32")

    def cast(self, x, dtype):
        if not isinstance(x, Value):
            return float(x) if dtype == "f32" else x
        if x.dtype == dtype:
            return x
        if (x.dtype, dtype) != ("i32", "f32"):
            self.fail(f"Can't turn {x.dtype} into {dtype}. For a mask, use tl.where(mask, 1.0, 0.0).")
        return self.emit("cast", [x], dtype, x.shape)

    def expand(self, x, shape):
        """Add axes of size 1. The elements keep their order."""
        if len(shape) > 2:
            self.fail("Tiles can have at most two axes.")
        return self.emit("expand", [x], x.dtype, shape, x.root)

    def broadcast(self, x, shape):
        """Repeat a tile until it has this shape. Scalars stay scalars, every thread has them anyway."""
        if not isinstance(x, Value) or x.shape == shape or not x.shape:
            return x
        if len(x.shape) < len(shape):
            x = self.expand(x, (1,) * (len(shape) - len(x.shape)) + x.shape)
        return x if x.shape == shape else self.emit("broadcast", [x], x.dtype, shape, x.root)

    def common_shape(self, *values):
        shapes = [v.shape for v in values if isinstance(v, Value)]
        try:
            return np.broadcast_shapes(*shapes)
        except ValueError:
            self.fail(f"These shapes don't fit together: {', '.join(map(str, shapes))}.")

    def match(self, a, b):
        """Give two operands the same type and shape. A float on either side makes both float."""
        for x in (a, b):
            if not isinstance(x, (Value, int, float)):
                self.fail(f"{x!r} is not a number or a tile.")
        types = [x.dtype if isinstance(x, Value) else "f32" if isinstance(x, float) else "i32" for x in (a, b)]
        if any(t not in ("f32", "i32") for t in types):
            self.fail(f"This does not work on {types[0]} and {types[1]}.")
        dtype, shape = "f32" if "f32" in types else "i32", self.common_shape(a, b)
        a, b = (self.broadcast(self.cast(x, dtype), shape) for x in (a, b))
        return a, b, dtype, shape

    def binary(self, kind, a, b):
        if not isinstance(a, Value) and not isinstance(b, Value):
            return PYTHON[kind](a, b)
        if kind not in BINARY:
            self.fail(f"`{kind.__name__}` is only supported on constexpr values.")
        name = BINARY[kind]
        pointers = [isinstance(x, Value) and x.dtype[0] == "*" for x in (a, b)]
        if any(pointers):
            pointer, offset = (a, b) if pointers[0] else (b, a)
            if name != "add" or all(pointers) or isinstance(offset, float) or getattr(offset, "dtype", "i32") != "i32":
                self.fail("The only arithmetic on arrays is `array + int offset`.")
            shape = self.common_shape(pointer, offset)
            args = [self.broadcast(pointer, shape), self.broadcast(offset, shape)]
            return self.emit("add", args, pointer.dtype, shape, pointer.root)
        if name == "and" and all(isinstance(x, Value) and x.dtype == "i1" for x in (a, b)):
            shape = self.common_shape(a, b)
            return self.emit("and", [self.broadcast(a, shape), self.broadcast(b, shape)], "i1", shape)
        a, b, dtype, shape = self.match(a, b)
        if name == "and" and dtype == "f32":
            self.fail("`&` works on masks and ints, not on floats.")
        if name == "div" and dtype == "i32":  # like Triton: int / int is a float
            a, b, dtype = self.cast(a, "f32"), self.cast(b, "f32"), "f32"
        return self.emit(name, [a, b], dtype, shape)

    # the tl functions

    def unary(self, name, x):
        x = self.as_value(x)
        if x.dtype != "f32" and not (name == "abs" and x.dtype == "i32"):
            self.fail(f"tl.{name} needs floats, this is {x.dtype}. Multiply by 1.0 first.")
        return self.emit(name, [x], x.dtype, x.shape)

    def tl_program_id(self, axis):
        if axis not in (0, 1, 2):
            self.fail("The axis of tl.program_id must be 0, 1 or 2.")
        return self.emit("program_id", [], "i32", axis=axis)

    def tl_arange(self, start, end):
        if type(start) is not int or type(end) is not int:
            self.fail("Both ends of tl.arange must be known at compile time. Pass sizes as tl.constexpr.")
        if not ((start == 0 or power_of_two(start)) and power_of_two(end) and power_of_two(end - start)):
            self.fail(f"Both ends of tl.arange must be powers of two (or start at 0), not {start} and {end}.")
        return self.emit("arange", [], "i32", (end - start,), start=start)

    def tl_full(self, shape, value, dtype):
        shape = shape if isinstance(shape, tuple) else (shape,)
        if not all(map(power_of_two, shape)) or len(shape) not in (1, 2):
            self.fail(f"A tile needs one or two sizes that are powers of two, not {shape}.")
        if not isinstance(dtype, tl.dtype) or getattr(value, "shape", ()):
            self.fail("tl.full needs a scalar value and a dtype, tl.float32 or tl.int32.")
        if dtype is tl.int32 and isinstance(value, float):
            self.fail(f"{value} is a float, but the tile is tl.int32.")
        return self.emit("full", [self.cast(value, dtype.name)], dtype.name, shape)

    def tl_zeros(self, shape, dtype):
        return self.tl_full(shape, 0, dtype)

    def memory(self, pointer, value, mask):
        """What load and store have in common: check the types, then give everything the same shape."""
        if not isinstance(pointer, Value) or pointer.dtype[0] != "*":
            self.fail("The first argument must be a pointer, for example x_ptr + offsets.")
        if mask is not None and getattr(mask, "dtype", None) != "i1":
            self.fail("The mask must come from a comparison, for example offsets < n.")
        shape = self.common_shape(pointer, value, mask)
        if shape and not pointer.shape:
            self.fail("The pointer is a single address, but the value or mask is a tile. Add offsets to it.")
        if value is not None:
            if pointer.dtype == "*i32" and (isinstance(value, float) or getattr(value, "dtype", "i32") != "i32"):
                self.fail("This array holds int32, but the value is a float.")
            value = self.broadcast(self.cast(value, pointer.dtype[1:]), shape)
        return self.broadcast(pointer, shape), value, self.broadcast(mask, shape), shape

    def tl_load(self, pointer, mask, other):
        if other is not None and mask is None:
            self.fail("`other=` needs a `mask=`.")
        pointer, other, mask, shape = self.memory(pointer, other, mask)
        return self.emit("load", [pointer, mask, other], pointer.dtype[1:], shape)

    def tl_store(self, pointer, value, mask):
        if value is None:
            self.fail("tl.store needs a value.")
        pointer, value, mask, _ = self.memory(pointer, value, mask)
        self.emit("store", [pointer, value, mask])

    def tl_maximum(self, x, y, kind="max"):
        if not isinstance(x, Value) and not isinstance(y, Value):
            return max(x, y) if kind == "max" else min(x, y)
        a, b, dtype, shape = self.match(x, y)
        return self.emit(kind, [a, b], dtype, shape)

    def tl_minimum(self, x, y):
        return self.tl_maximum(x, y, "min")

    def tl_where(self, condition, x, y):
        if getattr(condition, "dtype", None) != "i1":
            self.fail("The condition of tl.where must come from a comparison, for example x > 0.")
        x, y, dtype, _ = self.match(x, y)
        shape = self.common_shape(condition, x, y)
        args = [self.broadcast(v, shape) for v in (condition, x, y)]
        return self.emit("select", args, dtype, shape)

    def reduce(self, how, x, axis):
        if not isinstance(x, Value) or not x.shape or x.dtype not in ("f32", "i32"):
            self.fail("A reduction needs a tile of floats or ints.")
        axis = axis + len(x.shape) if isinstance(axis, int) and axis < 0 else axis
        if axis is not None and axis not in range(len(x.shape)):
            self.fail(f"This tile has the shape {x.shape}, so there is no axis {axis}.")
        shape = () if axis is None else x.shape[:axis] + x.shape[axis + 1 :]
        return self.emit("reduce", [x], x.dtype, shape, how=how, axis=axis)

    def tl_sum(self, input, axis):
        return self.reduce("add", input, axis)

    def tl_max(self, input, axis):
        return self.reduce("max", input, axis)

    def tl_dot(self, input, other):
        shapes = [getattr(x, "shape", ()) for x in (input, other)]
        if any(len(s) != 2 for s in shapes) or shapes[0][1] != shapes[1][0]:
            self.fail(f"tl.dot needs tiles of shape (M, K) and (K, N), not {shapes[0]} and {shapes[1]}.")
        if input.dtype != "f32" or other.dtype != "f32":
            self.fail("tl.dot only supports float32.")
        return self.emit("dot", [input, other], "f32", (shapes[0][0], shapes[1][1]))
