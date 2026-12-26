# tiny-triton

A very small Triton. It takes a Python kernel, prints PTX and lets the NVIDIA driver run it. It can also check its own kernels for races on a laptop that has no GPU.

It is a project to learn how a GPU compiler works. The whole package is under 1,500 lines of Python and needs only numpy. There is no LLVM, no MLIR and no CUDA toolkit in it.

## Try it without a GPU

You need git and [uv](https://docs.astral.sh/uv/).

```
git clone <this repo> && cd tiny-triton
uv run python -m tiny_triton check examples/softmax.py
```
```
PASS  output right, guard areas untouched, 0 races
```

Now leave out one barrier:

```
uv run python -m tiny_triton check examples/softmax.py --drop-barrier 1
```
```
RACE  read after write in shared memory, byte 2048
      thread 0  writes   softmax.py:15   m = tl.max(x, axis=1)
      thread 1  reads    softmax.py:16   x = x - m[:, None]
      no barrier between them. The output is still right here, so an output test can miss this.
```

That last sentence is the reason for the check. A missing barrier often still gives the right numbers. I ran into this in [an earlier post](https://devmanpreet5-portfolio.vercel.app/blog2/).

To see what each line of a kernel turns into:

```
uv run python -m tiny_triton explain examples/vector_add.py
```
```
  12      mask = offsets < n
        block   %mask: i1[256] = lt type=i32 %offsets, %n
        thread  %mask: i1 = lt type=i32 %offsets, %n
        thread  %mask.1: i1 = lt type=i32 %offsets.1, %n
        ptx     setp.lt.s32 %p0, %r4, %r0;
        ptx     setp.lt.s32 %p1, %r6, %r0;
```

## How it works

```
Python kernel
  | frontend.py   reads the Python syntax tree
Block IR          works on whole tiles
  | lower.py      gives the elements to threads, adds shared memory and barriers
Thread IR         what one thread does
  | ptx.py        prints text
PTX  -> runtime.py -> the driver compiles and runs it
```

Element `e` of a tile belongs to thread `e % T`. When a thread needs an element that it does not own, the owner writes it to shared memory, everyone waits at a barrier, and the thread reads it. The lowering remembers what was touched since the last barrier and adds a new one only when there is a conflict.

Loops have a trap. The writes of the next round can overtake the reads of this round, so sometimes a loop needs one more barrier at its end. `--drop-barrier 1` on `examples/matmul.py` shows what happens without it.

A kernel can run in three ways, and they have to agree: Block IR in numpy, Thread IR one thread at a time in Python, and PTX on a GPU.

## What the check looks for

- **Output.** Compared with numpy. Outputs start with a marker value, so cells that were never written show up.
- **Guard areas.** 32 KB on both sides of every array. If they change, the kernel wrote outside.
- **Races.** Two threads, the same address, at least one write, no barrier in between. Two threads that write the same value are only a note. Two programs that touch the same output cell are reported too.

Each check misses bugs that the others find. The tests break kernels on purpose and name the check that has to catch each bug.

## What it supports

`float32` and `int32` arrays, int and float scalars, `tl.constexpr`, `program_id`, `arange`, `load` and `store` with `mask`, `+ - * /`, comparisons, `&`, `exp`, `log`, `sqrt`, `abs`, `maximum`, `minimum`, `where`, `sum`, `max`, `zeros`, `full`, `dot`, `[:, None]`, and `for` over `range`.

It does not support function calls inside kernels, `if` on runtime values, 16-bit floats, atomics, async copies, tensor cores or more than one GPU. Unsupported code stops with the source line and a sentence on what to do.

The check only finds races that happen with the inputs and sizes you run. It is not a proof.

## Tests

```
uv run pytest -n auto
```

The GPU tests are skipped if there is no NVIDIA driver.

## Related work

[MoonshotAI/minitriton](https://github.com/MoonshotAI/minitriton), [HadXu/minitriton](https://github.com/HadXu/minitriton) and [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles). And of course [Triton](https://github.com/triton-lang/triton) itself.

Built with [Claude Code](https://claude.com/claude-code).
