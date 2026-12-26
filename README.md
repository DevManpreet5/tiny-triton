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

It is the same on a real GPU. I dropped each of the six barriers in softmax and matmul and ran every version 50 times on a Tesla T4. For five of them the output was right all 50 times. For the first barrier of matmul it was wrong all 50 times. The race check reports all six.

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

## Next to real Triton

The files in `examples/` also run under real Triton when only the two import lines change. I ran them in both on the same Tesla T4, and also 60 random kernels. All outputs of the examples were right in both. The random kernels work on numbers without rounding, and all 60 gave exactly the same output in both.

tiny-triton is slower in every row:

| Kernel | Size | Tile | tiny-triton | Triton | Slower by |
|---|---|---|---|---|---|
| vector add | 16,777,216 | 1024 | 0.909 ms | 0.847 ms | 1.07x |
| softmax | 4096 x 1024 | 1 x 1024 | 0.443 ms | 0.163 ms | 2.7x |
| softmax | 4096 x 1024 | 4 x 1024 | 0.261 ms | 0.167 ms | 1.6x |
| matmul | 1024 x 1024 x 1024 | 32 x 32 x 32 | 1.773 ms | 1.275 ms | 1.4x |
| matmul | 1024 x 1024 x 1024 | 64 x 64 x 16 | 1.618 ms | 0.469 ms | 3.4x |

Median of 100 launches after a warm-up, 4 warps, float32. Tesla T4, driver 580.178.04, Triton 3.6.0, torch 2.11.0+cu130, Python 3.13. This is one session. Times on Kaggle move from session to session, matmul the most. All numbers are in [kaggle/results/results.json](kaggle/results/results.json).

Floats are compared with a relative limit of 1e-5, plus 1e-6 of the largest value. PTX has no exp instruction, so exp(x) is 2^(x * log2(e)), and that can be off by up to 8.3e-6 at the far end of its range.

## What it supports

`float32` and `int32` arrays, int and float scalars, `tl.constexpr`, `program_id`, `arange`, `load` and `store` with `mask`, `+ - * /`, comparisons, `&`, `exp`, `log`, `sqrt`, `abs`, `maximum`, `minimum`, `where`, `sum`, `max`, `zeros`, `full`, `dot`, `[:, None]`, and `for` over `range`.

It does not support function calls inside kernels, `if` on runtime values, 16-bit floats, atomics, async copies, tensor cores or more than one GPU. Unsupported code stops with the source line and a sentence on what to do.

The check only finds races that happen with the inputs and sizes you run. It is not a proof.

## Tests

```
uv run pytest -n auto
```

The 263 GPU tests are skipped if there is no NVIDIA driver. On the T4 all of them pass. `kaggle/build.py` packs everything into one script for Kaggle.

## Related work

[MoonshotAI/minitriton](https://github.com/MoonshotAI/minitriton), [HadXu/minitriton](https://github.com/HadXu/minitriton) and [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles). And of course [Triton](https://github.com/triton-lang/triton) itself.

Built with [Claude Code](https://claude.com/claude-code).
