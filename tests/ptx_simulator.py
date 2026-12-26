"""Runs the PTX text itself, thread by thread, so that ptx.py is tested on a laptop too.

It knows only the instructions that ptx.py may print, and it is strict: an unknown instruction, a register that was
not declared or not written yet, or an operand of the wrong type is an error. It is no proof that the driver accepts
the text. The GPU run is.
"""

import itertools
import math
import re
import struct

from tiny_triton import interp

F32, S32, PRED, S64 = "%f", "%r", "%p", "%rd"  # the four kinds of registers
MATH = {  # instruction -> (kind of the result, kinds of the operands, what it computes)
    "add.rn.f32": (F32, (F32, F32), lambda a, b: a + b),
    "sub.rn.f32": (F32, (F32, F32), lambda a, b: a - b),
    "mul.rn.f32": (F32, (F32, F32), lambda a, b: a * b),
    "div.rn.f32": (F32, (F32, F32), interp.div),
    "fma.rn.f32": (F32, (F32, F32, F32), lambda a, b, c: a * b + c),
    "min.f32": (F32, (F32, F32), interp.fmin),
    "max.f32": (F32, (F32, F32), interp.fmax),
    "neg.f32": (F32, (F32,), lambda a: -a),
    "abs.f32": (F32, (F32,), abs),
    "sqrt.rn.f32": (F32, (F32,), lambda a: a**0.5 if a >= 0 else math.nan),
    "ex2.approx.f32": (F32, (F32,), lambda a: math.inf if a > 1000 else 2.0**a),
    "lg2.approx.f32": (F32, (F32,), lambda a: math.log2(a) if a > 0 else -math.inf if a == 0 else math.nan),
    "cvt.rn.f32.s32": (F32, (S32,), float),
    "add.s32": (S32, (S32, S32), lambda a, b: a + b),
    "sub.s32": (S32, (S32, S32), lambda a, b: a - b),
    "mul.lo.s32": (S32, (S32, S32), lambda a, b: a * b),
    "min.s32": (S32, (S32, S32), min),
    "max.s32": (S32, (S32, S32), max),
    "neg.s32": (S32, (S32,), lambda a: -a),
    "abs.s32": (S32, (S32,), abs),
    "and.b32": (S32, (S32, S32), lambda a, b: a & b),
    "shr.s32": (S32, (S32, S32), lambda a, b: a >> b),
    "and.pred": (PRED, (PRED, PRED), lambda a, b: a and b),
    "add.s64": (S64, (S64, S64), lambda a, b: a + b),
    "mad.wide.s32": (S64, (S32, S32, S64), lambda a, b, c: a * b + c),
    "selp.f32": (F32, (F32, F32, PRED), lambda a, b, on: a if on else b),
    "selp.b32": (S32, (S32, S32, PRED), lambda a, b, on: a if on else b),
    "mov.f32": (F32, (F32,), lambda a: a),
    "mov.b32": (S32, (S32,), lambda a: a),
    "mov.u32": (S32, (S32,), lambda a: a),
    "mov.b64": (S64, (S64,), lambda a: a),
}
COMPARE = {
    "lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b,
    "eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "neu": lambda a, b: a != b,
}  # fmt: skip
for name, test in COMPARE.items():
    if name != "ne":  # `ne` is false for NaN on floats, so ptx.py must never print it there
        MATH[f"setp.{name}.f32"] = PRED, (F32, F32), test
    if name != "neu":
        MATH[f"setp.{name}.s32"] = PRED, (S32, S32), test
WIDTH = {"f32": F32, "b32": S32, "b64": S64}
ROUND = {F32: interp.f32, S32: interp.i32, S64: int, PRED: bool}


class Simulator:
    def __init__(self, text):
        self.code, self.labels, self.declared = [], {}, set()
        self.name = re.search(r"\.entry (\w+)\(", text).group(1)
        self.kinds = re.findall(r"\.param \.(\w+) ", text.split("{")[0])
        for line in map(str.strip, text[text.index("{") + 1 : text.rindex("}")].split("\n")):
            if found := re.fullmatch(r"\.reg \.\w+ (%\w+)<(\d+)>;", line):
                self.declared |= {f"{found[1]}{i}" for i in range(int(found[2]))}
            elif line.endswith(":"):
                self.labels[line[:-1]] = len(self.code)
            elif line and not line.startswith("."):
                guard, rest = line[1:].split(" ", 1) if line[0] == "@" else (None, line)
                name, _, operands = rest.removesuffix(";").partition(" ")
                self.code.append((guard, name, [o.strip() for o in operands.split(",") if o.strip()], line))

    def run(self, memory, params, threads, grid):
        for z, y, x in itertools.product(*(range(n) for n in reversed(grid))):
            shared, waiting = {}, []
            waiting = [self.thread(memory, shared, params, t, (x, y, z)) for t in range(threads)]
            while waiting:
                at = [(thread, next(thread, None)) for thread in waiting]
                waiting = [thread for thread, place in at if place is not None]
                assert len({place for _, place in at}) == 1, "threads wait at different barriers"

    def thread(self, memory, shared, params, tid, program):
        registers, pc = {}, 0
        special = {"%tid.x": tid, "smem": 0} | {f"%ctaid.{a}": p for a, p in zip("xyz", program)}

        def value(operand, kind):
            if operand in special:
                return special[operand]
            if operand[0] == "%":
                assert re.fullmatch(kind + r"\d+", operand), f"{operand} should be {kind}"
                return registers[operand]
            if kind == F32:
                assert re.fullmatch("0f[0-9A-F]{8}", operand), f"{operand} is not a float"
                return struct.unpack("<f", bytes.fromhex(operand[2:])[::-1])[0]
            assert kind in (S32, S64) and -(2**31) <= int(operand) < 2**31, operand
            return int(operand)

        def write(register, kind, result):
            assert register in self.declared and re.fullmatch(kind + r"\d+", register), register
            registers[register] = result

        while True:
            guard, name, operands, line = self.code[pc]
            pc += 1
            if guard and not registers[guard]:
                continue
            kind, _, rest = name.partition(".")
            if name == "ret":
                return
            elif name == "bar.sync":
                yield pc
            elif name == "bra":
                pc = self.labels[operands[0]]
            elif name in MATH:
                result, wanted, function = MATH[name]
                assert len(operands) == len(wanted) + 1, line
                numbers = [value(o, k) for o, k in zip(operands[1:], wanted)]
                write(operands[0], result, ROUND[result](function(*numbers)))
            elif name.startswith("ld.param."):
                number = int(operands[1].strip("[]").removeprefix(f"{self.name}_param_"))
                assert self.kinds[number] == name.split(".")[2], line
                write(operands[0], {"u64": S64, "s32": S32, "f32": F32}[self.kinds[number]], params[number])
            elif kind in ("ld", "st"):
                space, width = rest.split(".")
                base, offset = operands[kind == "ld"].strip("[]").split("+")
                address = value(base, S32 if space == "shared" else S64) + int(offset)
                assert address % (8 if width == "b64" else 4) == 0, f"not aligned: {line}"
                view = None if space == "shared" else memory.views["f32" if width == "f32" else "i32"]
                if kind == "st":
                    number = value(operands[1], WIDTH[width])
                    if space == "shared":
                        shared[address] = number
                    else:
                        view[address // 4] = number
                else:
                    write(operands[0], WIDTH[width], shared[address] if space == "shared" else view.item(address // 4))
            else:
                raise AssertionError(f"unknown instruction: {line}")
