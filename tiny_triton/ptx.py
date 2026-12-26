"""Thread IR -> PTX text. Almost every op is one instruction.

Every instruction here was looked up in the PTX ISA docs. Float math uses the .rn forms, which round to nearest
and are never merged into a fused multiply-add, so + - * / and sqrt give the same bits as the interpreters.
"""

import math
import struct

from .ir import Value

REGISTER = {"f32": ("f32", "%f"), "i32": ("b32", "%r"), "i1": ("pred", "%p"), "*": ("b64", "%rd")}
SPECIAL = {"tid": "%tid.x", "ctaid": "%ctaid.{0}", "smem": "smem"}
PARAMETER = {"f32": "f32", "i32": "s32", "*": "u64"}
BINARY = {
    ("add", "f32"): "add.rn.f32", ("sub", "f32"): "sub.rn.f32", ("mul", "f32"): "mul.rn.f32",
    ("div", "f32"): "div.rn.f32", ("min", "f32"): "min.f32", ("max", "f32"): "max.f32", ("fma", "f32"): "fma.rn.f32",
    ("neg", "f32"): "neg.f32", ("abs", "f32"): "abs.f32", ("sqrt", "f32"): "sqrt.rn.f32",
    ("add", "i32"): "add.s32", ("sub", "i32"): "sub.s32", ("mul", "i32"): "mul.lo.s32", ("min", "i32"): "min.s32",
    ("max", "i32"): "max.s32", ("neg", "i32"): "neg.s32", ("abs", "i32"): "abs.s32", ("and", "i32"): "and.b32",
    ("shr", "i32"): "shr.s32", ("and", "i1"): "and.pred", ("cast", "f32"): "cvt.rn.f32.s32",
}  # fmt: skip


def base(dtype):
    """All pointers are the same to PTX."""
    return dtype if dtype in REGISTER else "*"


def number(x, dtype):
    if dtype == "f32":
        return f"0f{struct.unpack('<I', struct.pack('<f', x))[0]:08X}"
    return str(int(x))


class Ptx:
    """`lines` holds (text, line in the Python file) for the whole module."""

    def __init__(self, function):
        self.function, self.names, self.count = function, {}, {}
        first = function.source.first
        self.lines, self.labels, self.line, params = [], 0, first, []
        for i, p in enumerate(function.params):
            kind = PARAMETER[base(p.dtype)]
            params.append(f".param .{kind} {function.name}_param_{i}")
            self.put(f"ld.param.{kind} {self.name(p)}, [{function.name}_param_{i}];")
        self.write(function.body)
        self.put("ret;")
        body, entry = self.lines, f".visible .entry {function.name}({', '.join(params)})"
        head = [".version 6.3", ".target sm_75", ".address_size 64", "", entry, "{"]
        head += [f"    .reg .{REGISTER[k][0]} {REGISTER[k][1]}<{n}>;" for k, n in self.count.items()]
        if function.attrs["shared"]:
            head.append(f"    .shared .align 8 .b8 smem[{function.attrs['shared']}];")
        self.lines = [(text, first) for text in head] + body + [("}", first)]

    def text(self):
        return "\n".join(text for text, _ in self.lines) + "\n"

    def put(self, text):
        self.lines.append(("    " + text, self.line))

    def new(self, dtype):
        kind = base(dtype)
        n = self.count[kind] = self.count.get(kind, 0) + 1
        return f"{REGISTER[kind][1]}{n - 1}"

    def name(self, x, dtype=None):
        """A register, or a number written in the way this type needs."""
        if not isinstance(x, Value):
            return number(x, dtype)
        if x not in self.names:
            self.names[x] = self.new(x.dtype)
        return self.names[x]

    def move(self, out, x, dtype):
        self.put(f"mov.{REGISTER[base(dtype)][0]} {out}, {x if isinstance(x, str) else self.name(x, dtype)};")

    def write(self, body):
        for op in body:
            self.line = op.line
            method = getattr(self, "do_" + op.kind, None)
            if method:
                method(op)
            elif op.kind in SPECIAL:
                self.put(f"mov.u32 {self.name(op.out)}, {SPECIAL[op.kind].format('xyz'[op.attrs.get('axis', 0)])};")
            elif op.kind == "barrier":
                self.put("bar.sync 0;")
            elif op.kind in ("lt", "le", "gt", "ge", "eq", "ne"):
                compare = "neu" if op.kind == "ne" and op.dtype == "f32" else op.kind  # NaN != NaN is true
                a, b = (self.name(x, op.dtype) for x in op.args)
                self.put(f"setp.{compare}.{PARAMETER[op.dtype]} {self.name(op.out)}, {a}, {b};")
            elif op.kind == "add" and op.dtype[0] == "*":
                pointer, offset = self.name(op.args[0]), op.args[1]
                if isinstance(offset, Value):  # 32-bit offset * 4 bytes, then a 64-bit add
                    self.put(f"mad.wide.s32 {self.name(op.out)}, {self.name(offset)}, 4, {pointer};")
                else:
                    self.put(f"add.s64 {self.name(op.out)}, {pointer}, {offset * 4};")
            else:
                source = "i32" if op.kind == "cast" else op.dtype
                args = ", ".join(self.name(a, source) for a in op.args)
                self.put(f"{BINARY[op.kind, op.dtype]} {self.name(op.out)}, {args};")

    def do_exp(self, op):
        """There is no exp instruction: exp(x) = 2 ^ (x * log2(e)). ex2.approx is at most 2 ulp off."""
        t = self.new("f32")
        self.put(f"mul.rn.f32 {t}, {self.name(op.args[0], 'f32')}, {number(math.log2(math.e), 'f32')};")
        self.put(f"ex2.approx.f32 {self.name(op.out)}, {t};")

    def do_log(self, op):
        """log(x) = log2(x) * log(2). lg2.approx is off by at most 2^-22, absolute near 1 and relative elsewhere."""
        t = self.new("f32")
        self.put(f"lg2.approx.f32 {t}, {self.name(op.args[0], 'f32')};")
        self.put(f"mul.rn.f32 {self.name(op.out)}, {t}, {number(math.log(2), 'f32')};")

    def do_select(self, op):
        on, a, b = op.args
        a, b = self.name(a, op.dtype), self.name(b, op.dtype)
        self.put(f"selp.{REGISTER[op.dtype][0]} {self.name(op.out)}, {a}, {b}, {self.name(on)};")

    def do_ld(self, op):
        address, on, other = op.args
        out = self.name(op.out)
        if on is not None:  # a register keeps its old value when the load is switched off
            self.move(out, other, op.out.dtype)
        self.memory("ld", op, on, op.out.dtype, f"{out}, [{self.name(address)}+{op.attrs['offset']}]")

    def do_st(self, op):
        address, value, on = op.args
        dtype = op.attrs["type"]
        register = self.name(value) if isinstance(value, Value) else self.new(dtype)
        if not isinstance(value, Value):
            self.move(register, value, dtype)
        self.memory("st", op, on, dtype, f"[{self.name(address)}+{op.attrs['offset']}], {register}")

    def memory(self, kind, op, on, dtype, rest):
        guard = "" if on is None else f"@{self.name(on)} "
        self.put(f"{guard}{kind}.{op.attrs['space']}.{REGISTER[base(dtype)][0]} {rest};")

    def do_for(self, op):
        low, high, step, *inits = op.args
        phis, yields = op.attrs["phis"], op.attrs["yields"]
        index, done = self.name(op.attrs["index"]), self.new("i1")
        self.labels += 1
        start, end = f"$loop_{self.labels}", f"$done_{self.labels}"
        self.move(index, low, "i32")
        for phi, init in zip(phis, inits):
            self.move(self.name(phi), init, phi.dtype)
        self.lines.append((f"{start}:", op.line))
        self.put(f"setp.ge.s32 {done}, {index}, {self.name(high, 'i32')};")
        self.put(f"@{done} bra {end};")
        self.write(op.body)
        self.line = op.line
        # All phis change at the same time. If one takes the value of another, go through a copy.
        changes = [(phi, new) for phi, new in zip(phis, yields) if new is not phi]
        copies = {new: self.new(new.dtype) for _, new in changes if new in phis}
        for new, copy in copies.items():
            self.move(copy, new, new.dtype)
        for phi, new in changes:
            self.move(self.name(phi), copies.get(new, new), phi.dtype)
        self.put(f"add.s32 {index}, {index}, {step};")
        self.put(f"bra {start};")
        self.lines.append((f"{end}:", op.line))
