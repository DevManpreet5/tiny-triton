# tiny-triton

A very small Triton. It takes a Python kernel, prints PTX and lets the NVIDIA driver run it. It can also check its own kernels for races on a laptop that has no GPU.

It is a project to learn how a GPU compiler works. The whole package is under 1,500 lines of Python and needs only numpy. There is no LLVM, no MLIR and no CUDA toolkit in it.

## Try it without a GPU

You need git and [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/DevManpreet5/tiny-triton && cd tiny-triton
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

![Four threads with a barrier and without one](docs/barrier.svg)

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

Loops have a trap. The writes of the next round can overtake the reads of this round, so sometimes a loop needs one more barrier at its end. `check examples/matmul.py --drop-barrier 1` shows the race that appears without it.

A kernel can run in three ways, and they have to agree: Block IR in numpy, Thread IR one thread at a time in Python, and PTX on a GPU.

## What the check looks for

- **Output.** Compared with the right answer, if the file gives one, as the examples do. Outputs start with a marker value, so cells that were never written show up. Without a right answer the reference is only the Block IR. That finds compiler bugs, but not a mistake in the kernel.
- **Guard areas.** 32 KB on both sides of every array. If they change, the kernel wrote outside.
- **Races.** Two threads, the same address, at least one write, no barrier in between. Two threads that write the same value are only a note. Two programs that touch the same output cell are reported too.

Each check misses bugs that the others find. The tests break kernels on purpose and name the check that has to catch each bug.

## On a real GPU

I dropped each of the 14 barriers in softmax, matmul and attention, one at a time, and ran every version 50 times on a Tesla T4.

| Barrier that was dropped | Wrong output on the T4 |
|---|---|
| matmul, barrier 0 | 50 of 50 runs |
| attention, barrier 0 | 50 of 50 runs |
| attention, barrier 6 | 50 of 50 runs |
| the other 11 | 0 of 50 runs |

The three that went wrong are the ones before a dot reads its tiles. In [an earlier session](kaggle/results/earlier-session.json), attention without barrier 0 was right in 2 of 50 runs, so an output test would sometimes let it through. The race check reports all 14 every time, without a GPU.

## The ping-pong bug, in small

The post above ends with a bug in Triton. Its ping-pong schedule lets one half of the threads run a barrier ahead of the other half. That is safe as long as the loop has only the barriers that the schedule was made for. `demos/pingpong.py` is a small model of it, written by hand in Thread IR:

```
uv run python demos/pingpong.py
```
```
ping-pong off  rounding step off
PASS  output right, guard areas untouched, 0 races

ping-pong on   rounding step off
PASS  output right, guard areas untouched, 0 races

ping-pong off  rounding step on
PASS  output right, guard areas untouched, 0 races

ping-pong on   rounding step on
RACE  read after write in shared memory, byte 384
      thread 32 writes   pingpong.py:30   v = x[(i + 1) * 64 + t]; scale[t] = abs(v)      # rounding, part 1
      thread 0  reads    pingpong.py:31   v = v / max(scale)          # rounding, part 2: reads all scales
      no barrier between them. The output is still right here, so an output test can miss this.
```

"Here" means in the interpreter, where all threads move at the same speed. On the T4 the last one was wrong in 50 of 50 runs, and the other three were right. It is a model of the schedule, not of the machine code in the post.

## Next to real Triton

The files in `examples/` also run under real Triton when only the two import lines change. I ran them in both on the same T4, and all outputs were right in both. I also ran 200 random kernels in both. They work on numbers without rounding, and every one gave exactly the same output.

tiny-triton is slower in every row:

| Kernel | Size | Tile | tiny-triton | Triton | Slower by |
|---|---|---|---|---|---|
| vector add | 16,777,216 | 1024 | 0.92 ms | 0.86 ms | 1.1x |
| softmax | 4096 x 1024 | 1 x 1024 | 0.37 ms | 0.16 ms | 2.3x |
| softmax | 4096 x 1024 | 4 x 1024 | 0.23 ms | 0.17 ms | 1.4x |
| matmul | 1024 x 1024 x 1024 | 32 x 32 x 32 | 1.42 ms | 1.14 ms | 1.2x |
| matmul | 1024 x 1024 x 1024 | 64 x 64 x 16 | 1.20 ms | 0.68 ms | 1.8x |
| attention | 4096 queries, 128 keys, 64 wide | 8 x 128 x 32 | 0.47 ms | 0.22 ms | 2.1x |

Median of 100 launches, 4 warps, float32. The GPU was warmed up first and both took turns. Tesla T4, driver 580.178.04, Triton 3.6.0, torch 2.11.0+cu130, Python 3.13. Times on Kaggle move from session to session. All numbers are in [kaggle/results/results.json](kaggle/results/results.json), and `scripts/table.py` prints both tables from it.

Floats are compared with a relative limit of 1e-5. PTX has no exp instruction, so exp(x) is 2^(x * log2(e)), and that can be off by about 4e-6 at the far end of its range. On the T4 the largest error in 4,096 values was 3.8e-6. Sums that cancel out get a little on top.

## What it supports

`float32` and `int32` arrays, int and float scalars, `tl.constexpr`, `program_id`, `arange`, `load` and `store` with `mask`, `+ - * /`, comparisons, `&`, `exp`, `log`, `sqrt`, `abs`, `maximum`, `minimum`, `where`, `sum`, `max`, `zeros`, `full`, `dot`, `[:, None]`, and `for` over `range`.

It does not support function calls inside kernels, `if` on runtime values, 16-bit floats, atomics, async copies, tensor cores or more than one GPU. Unsupported code stops with the source line and a sentence on what to do.

Known limits of the check:

- It only finds what happens with the inputs and sizes you run. It is not a proof.
- A sum whose parts almost cancel out can have more rounding than the limit allows. Then a correct kernel fails.
- On a GPU, `tl.log` has an absolute error of up to 2^-22 for values around 1. If the value is closer to 1 than about 2%, that is more than the limit, and a check on the GPU can fail.
- `tl.max` ignores NaN, so it can hide that a masked load without `other=` gave undefined values.

## Tests

```
uv run pytest -n auto
```

This runs on a laptop in a few seconds. It includes random kernels, and a small simulator that runs the PTX text and has to agree with the other two.

The 284 GPU tests are skipped if there is no NVIDIA driver. On the T4 all of them pass. `kaggle/build.py` packs everything into one script for Kaggle.

## Related work

[MoonshotAI/minitriton](https://github.com/MoonshotAI/minitriton), [HadXu/minitriton](https://github.com/HadXu/minitriton) and [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles). And of course [Triton](https://github.com/triton-lang/triton) itself.

Built with [Claude Code](https://claude.com/claude-code).
