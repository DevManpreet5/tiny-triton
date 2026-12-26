"""Block IR -> Thread IR.

A program has T threads. Element e of a tile, counted flat, belongs to thread e % T. A thread keeps its elements
in slots: slot k holds element k * T + t. Tiles have power-of-two sizes, so every position a thread needs is a
constant plus a few registers. `Index` keeps it in that form.

When a thread needs an element it does not own, there are two ways:
  1. The value comes only from arange, constants and scalars. The thread computes it again.
  2. Otherwise the owners write the tile to shared memory, and the reader takes it from there after a barrier.

Barriers are not placed by hand. `access` knows what was touched since the last barrier and adds one on a conflict.
"""

from dataclasses import dataclass
from math import prod as elements

from .ir import SIZE, CompileError, Function, Op, Value

MAX_SHARED = 48 * 1024
UNROLL = 8  # steps of a dot in one round of its loop. On a T4 this was up to twice as fast as 1.
UNDEFINED = {"f32": float("nan"), "i32": -889275714}  # what a masked load without `other=` gives
RECOMPUTE = {
    "arange", "full", "expand", "broadcast", "cast", "add", "sub", "mul", "div", "min", "max", "and", "neg", "abs",
    "exp", "log", "sqrt", "select", "lt", "le", "gt", "ge", "eq", "ne",
}  # fmt: skip


@dataclass(frozen=True)
class Index:
    """const + register * factor + ... , known up to the registers at compile time."""

    const: int = 0
    terms: tuple = ()  # (register, factor)

    def __add__(self, other):
        if isinstance(other, int):
            return Index(self.const + other, self.terms)
        terms = dict(self.terms)
        for register, factor in other.terms:
            terms[register] = terms.get(register, 0) + factor
        return Index(self.const + other.const, tuple(terms.items()))

    def __mul__(self, factor):
        return Index(self.const * factor, tuple((r, f * factor) for r, f in self.terms))


def lower(block, num_warps):
    return Lower(block, num_warps).function


def drop_barrier(function, number):
    """The same Thread IR without one barrier."""

    def copy(body):
        kept = [op for op in body if not (op.kind == "barrier" and op.attrs["id"] == number)]
        return [Op(op.kind, op.args, op.out, op.line, op.attrs, copy(op.body)) for op in kept]

    if not 0 <= number < function.attrs["barriers"]:
        raise ValueError(f"There is no barrier {number}. This kernel has {function.attrs['barriers']}, counted from 0.")
    return Function(function.name, function.params, function.source, copy(function.body), function.attrs)


class Lower:
    def __init__(self, block, num_warps):
        if not isinstance(num_warps, int) or num_warps not in (1, 2, 4, 8, 16, 32):
            raise CompileError(f"num_warps must be 1, 2, 4, 8, 16 or 32, not {num_warps}.")
        self.T, self.source, self.line = num_warps * 32, block.source, block.source.first
        self.function = Function(block.name, block.params, block.source)
        self.body = self.function.body
        self.known = [{}]  # registers that can be reused, one dict for each loop we are in
        self.slots = {p: [p] for p in block.params}  # block value -> one register for each slot
        self.definition = {}  # block value -> its op, for values that can be computed again
        self.views = {}  # block value -> the expand op that made it. The elements stay where they are.
        self.lines = {}  # block value -> the line that made it
        self.pending, self.head, self.open = {}, [], True  # for the barriers, see access()
        self.regions, self.barriers = [], 0
        self.tid = self.emit("tid", [], "i32", "t")
        self.shared = self.emit("smem", [], "i32", "smem")
        self.top, self.body = self.body, []  # positions are computed once, before everything else
        self.lower(block.body)
        if not self.regions:
            self.top = [op for op in self.top if op.out is not self.shared]
        self.function.body = self.top + self.body
        size = sum(r["bytes"] for r in self.regions)
        if size > MAX_SHARED:
            tiles = "".join(f"\n    {r['bytes']:>7} bytes  {r['what']}, line {r['line']}" for r in self.regions)
            raise CompileError(
                f"{block.name} needs {size} bytes of shared memory, but a block has {MAX_SHARED}. "
                f"Use smaller tiles. These need it:{tiles}"
            )
        self.function.attrs.update(threads=self.T, shared=size, barriers=self.barriers)

    def emit(self, kind, args, dtype=None, name="", line=None, **attrs):
        out = Value(dtype, (), name) if dtype else None
        self.body.append(Op(kind, list(args), out, line or self.line, attrs))
        return out

    def once(self, key, make):
        """Reuse a register if this key was already computed in this loop or around it."""
        for scope in reversed(self.known):
            if key in scope:
                return scope[key]
        self.known[-1][key] = result = make()
        return result

    def at_top(self, kind, args, dtype, name, **attrs):
        """Like emit, but only once and before the first loop, so that it can be used everywhere."""
        key = (kind, *args)
        if key not in self.known[0]:
            self.known[0][key] = Value(dtype, (), name)
            self.top.append(Op(kind, list(args), self.known[0][key], self.source.first, attrs))
        return self.known[0][key]

    # positions

    def position(self, shape, slot):
        """Where the element in this slot sits, as one Index for each axis."""
        flat = Index(slot * self.T, ((self.tid, 1),))
        if sum(n > 1 for n in shape) < 2:
            return tuple(Index() if n == 1 else flat for n in shape)
        columns = shape[1]
        if self.T <= columns:  # a row is spread over all threads
            return Index(flat.const // columns), Index(flat.const % columns, flat.terms)
        shift = columns.bit_length() - 1
        row = self.at_top("shr", [self.tid, shift], "i32", "row")
        column = self.at_top("and", [self.tid, columns - 1], "i32", "col")
        return Index(flat.const // columns, ((row, 1),)), Index(0, ((column, 1),))

    def positions(self, shape):
        return [self.position(shape, k) for k in range(max(1, elements(shape) // self.T))]

    def active(self, shape):
        """A predicate that is off in threads that own nothing of this tile. None if every thread has something. That
        is also so for a scalar, which all threads have."""
        n = elements(shape)
        if n >= self.T or not shape:
            return None
        return self.at_top("lt", [self.tid, n], "i1", "active", type="i32")

    def register(self, index):
        """Compute an Index into a register, or give the plain number if there is no register in it."""

        def math(kind, a, b):
            return self.once((kind, a, b), lambda: self.emit(kind, [a, b], "i32"))

        result = None
        for register, factor in index.terms:
            term = register if factor == 1 else math("mul", register, factor)
            result = math("add", result, term) if result else term
        return index.const if not result else math("add", result, index.const) if index.const else result

    # reading a value

    def read(self, value, index=(), active=None):
        """A register with the element of `value` at `index`, wherever it comes from."""
        if not isinstance(value, Value):
            return value  # a number, or None
        if not value.shape:
            return self.slots[value][0]
        if value in self.views:
            return self.compute(self.views[value], index, active)
        if value in self.definition:
            return self.once((value, index), lambda: self.compute(self.definition[value], index, active))
        own = self.positions(value.shape)
        if index in own and elements(value.shape) > 1:
            return self.slots[value][own.index(index)]
        flat = index[0] if len(index) == 1 else index[0] * value.shape[1] + index[1]
        region = self.publish(value)
        self.access(region, "read")
        return self.once((region, index, active), lambda: self.load_shared(region, flat, active, value.name))

    def compute(self, op, index, active):
        """One element of the result of an op that works element by element."""
        if op.kind == "full":
            return self.read(op.args[0])
        if op.kind == "arange":
            return self.register(index[0] + op.attrs["start"])
        if op.kind == "expand":
            axis = 1 if op.out.shape[0] == 1 else 0  # the one that is not new
            return self.read(op.args[0], (index[axis],), active)
        if op.kind == "broadcast":
            source = tuple(Index() if n == 1 else i for n, i in zip(op.args[0].shape, index))
            return self.read(op.args[0], source, active)
        args = [self.read(a, index, active) for a in op.args]
        return self.emit(op.kind, args, op.out.dtype, op.out.name, op.line, **op.attrs)

    # shared memory and barriers

    def region(self, what, count, dtype, line):
        size = count * SIZE.get(dtype, 4)
        start = sum(r["bytes"] for r in self.regions)
        padding = -size % 8  # so that the next region can hold pointers
        self.regions.append(dict(what=what, bytes=size + padding, line=line, start=start, dtype=dtype))
        return len(self.regions) - 1

    def address(self, region, index):
        """(register, offset in bytes) of one cell of a region."""
        index = index * SIZE.get(self.regions[region]["dtype"], 4) + Index(0, ((self.shared, 1),))
        return self.register(Index(0, index.terms)), index.const + self.regions[region]["start"]

    def load_shared(self, region, index, active, name=""):
        base, offset = self.address(region, index)
        dtype = self.regions[region]["dtype"]
        kind = "i32" if dtype == "i1" else dtype
        other = None if active is None else UNDEFINED.get(kind, 0)
        out = self.emit("ld", [base, active, other], kind, name, space="shared", offset=offset)
        return self.emit("ne", [out, 0], "i1", name, type="i32") if dtype == "i1" else out

    def store_shared(self, region, index, value, active, line):
        dtype = self.regions[region]["dtype"]
        if dtype == "i1":  # there are no 1-bit cells
            value, dtype = self.emit("select", [value, 1, 0], "i32", line=line), "i32"
        base, offset = self.address(region, index)
        self.emit("st", [base, value, active], line=line, type=dtype, space="shared", offset=offset)

    def publish(self, value):
        """The owners write a tile to shared memory. The line is the one that made the value."""

        def write():
            line, what = self.lines[value], f"{value.name or 'a tile'} {list(value.shape)}"
            region = self.region(what, elements(value.shape), value.dtype, line)
            self.access(region, "write")
            for k, register in enumerate(self.slots[value]):
                self.store_shared(region, Index(k * self.T, ((self.tid, 1),)), register, self.active(value.shape), line)
            return region

        return self.once(("region", value), write)

    def access(self, region, mode):
        """Call this before touching a region. Adds a barrier if other threads may still be busy with it."""
        if self.pending.get(region, mode) != mode:
            self.barrier()
        self.pending[region] = mode
        if self.open:
            self.head.append((region, mode))

    def barrier(self):
        self.emit("barrier", [], id=self.barriers)
        self.barriers += 1
        self.pending, self.open = {}, False

    def loop(self, low, high, step, inits, like, make_body):
        """Emit a loop. Each phi gets its type and name from `like`. make_body(index, phis) returns the next values."""
        phis = [Value(v.dtype, (), v.name) for v in like]
        index, line = Value("i32", (), "i"), self.line
        around, head, was_open = self.body, self.head, self.open
        before = dict(self.pending)
        self.body, self.head, self.open = [], [], True
        self.known.append({})
        yields = make_body(index, phis)
        self.line = line
        # The trap: the first accesses of the next round can overtake the last ones of this round. `head` holds
        # what a round touches before its first barrier, `pending` what it touches after its last one.
        if any(self.pending.get(region, mode) != mode for region, mode in self.head):
            self.barrier()
        self.known.pop()
        op = Op("for", [low, high, step, *inits], None, line, dict(index=index, phis=phis, yields=yields), self.body)
        around.append(op)
        # The loop may run zero times, so what was pending before it still is, and its barriers don't count.
        for region, mode in before.items():
            self.pending[region] = "write" if "write" in (mode, self.pending.get(region)) else mode
        self.head = head + self.head if was_open else head
        self.body, self.open = around, was_open
        return phis

    # one method for each kind of op

    def lower(self, body):
        for op in body:
            self.line = op.line
            if op.out:
                self.lines[op.out] = op.line
            tiles = [a for a in op.args if isinstance(a, Value) and a.shape]
            if op.out and op.out.shape and op.kind in RECOMPUTE and all(a in self.definition for a in tiles):
                self.definition[op.out] = op  # nothing to do until someone reads it
            elif op.kind == "expand":
                self.views[op.out] = op
            elif op.kind in RECOMPUTE:
                active = self.active(op.out.shape)
                self.slots[op.out] = [self.compute(op, index, active) for index in self.positions(op.out.shape)]
            else:
                getattr(self, "do_" + op.kind)(op)

    def do_program_id(self, op):
        self.slots[op.out] = [self.emit("ctaid", [], "i32", op.out.name, axis=op.attrs["axis"])]

    def both(self, a, b):
        """The `and` of two predicates, where None means always."""
        if a is None or b is None:
            return b if a is None else a
        return self.once(("both", a, b), lambda: self.emit("and", [a, b], "i1"))

    def do_load(self, op):
        pointer, mask, other = op.args
        active, registers = self.active(op.out.shape), []
        for index in self.positions(op.out.shape):
            on = self.both(self.read(mask, index, active), active)
            default = UNDEFINED[op.out.dtype] if other is None else self.read(other, index, active)
            args = [self.read(pointer, index, active), on, None if on is None else default]
            attrs = dict(space="global", offset=0, root=pointer.root)
            registers.append(self.emit("ld", args, op.out.dtype, op.out.name, **attrs))
        self.slots[op.out] = registers

    def do_store(self, op):
        pointer, value, mask = op.args
        active = self.active(pointer.shape or (1,))  # a single address is written by thread 0 only
        for index in self.positions(pointer.shape):
            on = self.both(self.read(mask, index, active), active)
            args = [self.read(pointer, index, active), self.read(value, index, active), on]
            self.emit("st", args, type=pointer.dtype[1:], space="global", offset=0, root=pointer.root)

    def do_reduce(self, op):
        """Each thread first reduces what it owns. If a result still needs several threads, their partial results go
        through shared memory, and the owner of the result reduces those."""
        x, how, axis = op.args[0], op.attrs["how"], op.attrs["axis"]
        dtype, name, shape, size = x.dtype, op.out.name, op.out.shape, elements(x.shape)
        partial, active = {}, self.active(x.shape)  # partial: position of the result -> what this thread has of it
        for index in self.positions(x.shape):
            target = index[1 - axis] if shape else Index()
            value = self.read(x, index, active)
            partial[target] = self.emit(how, [partial[target], value], dtype, name) if target in partial else value
        # `parts` threads hold a part of the same result, and `part` says which of them this thread is.
        if not shape:
            parts, part = min(size, self.T), Index(0, ((self.tid, 1),))
        else:
            results_at_once = min(x.shape[1], self.T) if axis == 0 else 1
            parts, part = min(x.shape[axis], self.T // results_at_once), Index(0, index[axis].terms)
        if parts == 1 and shape:
            self.slots[op.out] = [partial[index[0]] for index in self.positions(shape)]
            return
        region = self.region(f"{name or 'result'}, partial results", elements(shape) * parts, dtype, op.line)
        self.access(region, "write")
        for target, value in partial.items():
            self.store_shared(region, target * parts + part, value, active, op.line)
        self.access(region, "read")
        start = {"add": {"f32": 0.0, "i32": 0}, "max": {"f32": float("nan"), "i32": -(2**31)}}[how][dtype]
        mine, owner = self.positions(shape), self.active(shape)

        def body(i, totals):
            cells = [(index[0] if index else Index()) * parts + Index(0, ((i, 1),)) for index in mine]
            values = [self.load_shared(region, cell, owner) for cell in cells]
            return [self.emit(how, [t, v], dtype, name) for t, v in zip(totals, values)]

        self.slots[op.out] = self.loop(0, parts, 1, [start] * len(mine), [op.out] * len(mine), body)

    def do_dot(self, op):
        a, b = op.args
        tiles = [self.views[x].args[0] if x in self.views else x for x in op.args]
        regions = [self.publish(x) for x in tiles if x not in self.definition]
        for region in regions:  # wait here, not in every round of the loop below
            self.access(region, "read")
        mine, active, n = self.positions(op.out.shape), self.active(op.out.shape), op.out.name

        def body(k, totals):
            steps = [Index(i, ((k, 1),)) for i in range(UNROLL)]  # all reads first, so that they overlap
            pairs = [[(self.read(a, (r, i), active), self.read(b, (i, c), active)) for r, c in mine] for i in steps]
            for step in pairs:
                totals = [self.emit("fma", [x, y, total], "f32", n) for (x, y), total in zip(step, totals)]
            return totals

        self.slots[op.out] = self.loop(0, a.shape[1], UNROLL, [0.0] * len(mine), [op.out] * len(mine), body)

    def do_for(self, op):
        phis, inits, like = op.attrs["phis"], [], []  # one entry for each slot of each phi
        for phi, init in zip(phis, op.args[3:]):
            active = self.active(phi.shape)
            inits += [self.read(init, index, active) for index in self.positions(phi.shape)]
            like += [phi] * len(self.positions(phi.shape))

        def body(index, registers):
            self.slots[op.attrs["index"]], rest = [index], iter(registers)
            index.name = op.attrs["index"].name
            for phi in phis:
                self.slots[phi] = [next(rest) for _ in self.positions(phi.shape)]
                self.lines[phi] = op.line
            self.lower(op.body)
            self.line, yields = op.line, []
            for phi, new in zip(phis, op.attrs["yields"]):
                active = self.active(phi.shape)
                yields += [self.read(new, index, active) for index in self.positions(phi.shape)]
            return yields

        low, high = self.read(op.args[0]), self.read(op.args[1])
        self.loop(low, high, op.args[2], inits, like, body)
