"""Writes random kernels in plain Triton syntax. Used by the fuzz test here and by the GPU run."""

import random

SIZES = (1, 2, 8, 32, 64, 256)
LIMIT = 1024  # elements in a tile, so that a kernel runs in well under a second
HEAD = """import tiny_triton as triton
import tiny_triton.language as tl


@triton.jit
def fuzz(x_ptr, i_ptr, out_ptr, iout_ptr, n, scale):
    pid = tl.program_id(0)
"""


class Writer:
    def __init__(self, seed):
        self.random = random.Random(seed)
        self.lines, self.tiles, self.count, self.tab = [], {}, 0, "    "  # tiles: name -> (type, shape)

    def new(self, code, dtype, shape):
        name = f"v{self.count}"
        self.count += 1
        self.lines.append(f"{self.tab}{name} = {code}")
        self.tiles[name] = dtype, shape
        return name

    def pick(self, test=lambda dtype, shape: True):
        found = [name for name, (dtype, shape) in self.tiles.items() if test(dtype, shape)]
        return self.random.choice(found) if found else None

    def load(self, shape=None, array=None):
        r = self.random
        shape = shape or r.choice([(r.choice(SIZES),), (r.choice(SIZES[:5]), r.choice(SIZES[:4]))])
        if len(shape) == 2 and shape[0] * shape[1] > LIMIT:
            shape = shape[0], 8
        if len(shape) == 1:
            index = f"pid * 7 + tl.arange(0, {shape[0]})"
        else:
            index = f"pid * 7 + tl.arange(0, {shape[0]})[:, None] * {shape[1]} + tl.arange(0, {shape[1]})[None, :]"
        index = self.new(index, "i32", shape)
        array = array or r.choice(["x_ptr", "x_ptr", "i_ptr"])
        dtype = "f32" if array == "x_ptr" else "i32"
        other = r.choice(["0", "1", "scale"]) if dtype == "f32" else "3"
        return self.new(f"tl.load({array} + {index}, mask={index} < n, other={other})", dtype, shape)

    def step(self):
        r = self.random
        kinds = ["load", "binary", "binary", "broadcast", "broadcast", "reduce", "reduce", "where", "unary", "dot"]
        kind = r.choice(kinds)
        a = self.pick()
        if kind == "load" or a is None:
            return self.load()
        dtype, shape = self.tiles[a]
        if kind == "unary":
            code = r.choice(["tl.abs({})", "-{}", "{} * 2", "tl.maximum({}, 1)"]).format(a)
            return self.new(code, dtype, shape)
        if kind == "binary":
            b = self.pick(lambda d, s: s == shape or s == ()) or a
            both = "f32" if "f32" in (dtype, self.tiles[b][0]) else "i32"
            code = r.choice(["{} + {}", "{} - {}", "tl.minimum({}, {})", "tl.maximum({}, {})"]).format(a, b)
            return self.new(code, both, shape or self.tiles[b][1])
        if kind == "where":
            return self.new(f"tl.where({a} > 0, {a}, {r.choice(['0', '5', a])})", dtype, shape)
        if kind == "broadcast":
            a = self.pick(lambda d, s: len(s) == 1)
            if a is None:
                return self.load()
            dtype, (n,) = self.tiles[a]
            b = self.pick(lambda d, s: len(s) == 1 and s[0] * n <= LIMIT)
            if b is None:
                return self.new(f"{a} - {a}[None, :]", dtype, (1, n))
            both = "f32" if "f32" in (dtype, self.tiles[b][0]) else "i32"
            return self.new(f"{a}[:, None] + {b}[None, :]", both, (n, self.tiles[b][1][0]))
        if kind == "reduce":
            a = self.pick(lambda d, s: s)
            if a is None:
                return self.load()
            dtype, shape = self.tiles[a]
            axis = r.choice([None, *range(len(shape))])
            left = () if axis is None else shape[:axis] + shape[axis + 1 :]
            return self.new(f"tl.{r.choice(['sum', 'max'])}({a}, axis={axis})", dtype, left)
        a = self.pick(lambda d, s: d == "f32" and len(s) == 2 and s[1] >= 16)
        if a is None:
            a = self.load((r.choice(SIZES[:4]), 32), "x_ptr")
        k = self.tiles[a][1][1]
        rows = self.tiles[a][1][0]
        b = self.pick(lambda d, s: d == "f32" and len(s) == 2 and s[0] == k and rows * s[1] * k <= 8192)
        if b is None:
            index = self.new(f"tl.arange(0, {k})[:, None] * 2 + tl.arange(0, 2)[None, :]", "i32", (k, 2))
            b = self.new(f"tl.load(x_ptr + {index}, mask={index} < n, other=0)", "f32", (k, 2))
        return self.new(f"tl.dot({a} * 0.125, {b})", "f32", (self.tiles[a][1][0], self.tiles[b][1][1]))

    def loop(self, depth=0):
        """Carry one float and one int tile, with whatever happens in between. Sometimes with a loop in the loop, and
        with limits that are known only at run time or that make it run zero times."""
        carried = [self.pick(lambda d, s: d == "f32"), self.pick(lambda d, s: d == "i32")]
        carried = [name for name in carried if name]
        outside = dict(self.tiles)
        index, limits = f"i{self.count}_{depth}", ["3", "2", "0", "pid", "pid + 1", "tl.load(i_ptr + 5) & 3"]
        self.lines.append(f"{self.tab}for {index} in range(0, {self.random.choice(limits)}):")
        self.tab += "    "
        for _ in range(self.random.randint(1, 4)):
            self.step()
        if carried and self.random.random() < 0.5:
            dtype, shape = self.tiles[carried[-1]]
            self.new(f"{carried[-1]} + {index}", dtype, shape)
        if depth < 1 and self.random.random() < 0.4:
            self.loop(depth + 1)
        for name in carried:
            dtype, shape = outside[name]
            new = self.pick(lambda d, s, dtype=dtype, shape=shape: (d, s) == (dtype, shape))
            self.lines.append(f"{self.tab}{name} = tl.minimum({name} + {new}, 100) - 1")
        if not carried:
            self.lines.append(f"{self.tab}pass")
        self.tab, self.tiles = self.tab[4:], outside

    def store(self):
        """Every tile ends up in the output, each at its own place, so that nothing can go wrong unseen."""
        place = 0
        for name, (dtype, shape) in self.tiles.items():
            rows, columns = {0: (1, 1), 1: (*shape, 1), 2: shape}[len(shape)]
            index = {
                0: "",
                1: f" + tl.arange(0, {rows})",
                2: f" + tl.arange(0, {rows})[:, None] * {columns} + tl.arange(0, {columns})[None, :]",
            }[len(shape)]
            array = "out_ptr" if dtype == "f32" else "iout_ptr"
            self.lines.append(f"    tl.store({array} + pid * 100000 + {place}{index}, {name})")
            place += rows * columns
        return place


def write_kernel(seed, steps=7):
    writer = Writer(seed)
    writer.load()
    for i in range(steps):
        writer.step()
        if i == steps // 2 and writer.random.random() < 0.6:
            writer.loop()
    writer.store()
    return HEAD + "\n".join(writer.lines) + "\n"
