<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.gif">
  <img src="docs/img/hero-light.gif" width="860" alt="A very small Triton. Python kernel in, PTX out, in under 1,500 lines. And it finds missing barriers without a GPU. Four balls run to a line, wait for the last one, and go on together.">
</picture>

<p align="center">
  <a href="#try-it"><b>Try it without a GPU</b></a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#next-to-real-triton">Next to real Triton</a> ·
  <a href="demos/pingpong.py">The ping-pong bug, in small</a> ·
  <a href="https://devmanpreet5-portfolio.vercel.app/blog2/index.html">The post behind it</a>
</p>

I wanted to know how a GPU compiler works, so I built a small one. It takes a kernel in real Triton syntax, prints PTX and lets the NVIDIA driver run it. There is no LLVM, no MLIR and no CUDA toolkit in it, only Python and numpy.

It can also **check its own kernels for races on a laptop that has no GPU**. That part comes from [an earlier project](https://github.com/DevManpreet5/rocjitsu-kernel-check), where I learned that a missing barrier usually still gives the right answer.

## Try it

You need [uv](https://docs.astral.sh/uv/) and no GPU.

```bash
git clone https://github.com/DevManpreet5/tiny-triton && cd tiny-triton
```

```bash
uv run python -m tiny_triton check examples/softmax.py
```
```text
PASS  output right, guard areas untouched, 0 races
```

Now leave out one barrier:

```bash
uv run python -m tiny_triton check examples/softmax.py --drop-barrier 1
```
```text
RACE  read after write in shared memory, byte 2048
      thread 0  writes   softmax.py:15   m = tl.max(x, axis=1)
      thread 1  reads    softmax.py:16   x = x - m[:, None]
      no barrier between them. The output is still right here, so an output test can miss this.
```

## Why a missing barrier is hard to see

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/barrier-dark.gif">
  <img src="docs/img/barrier-light.gif" width="860" alt="Four threads each write one cell and then all read cell 3. With a barrier the reads wait for the last write. Without it, three threads read before thread 3 has finished writing.">
</picture>

I dropped each of the 14 barriers in three kernels, one at a time, and ran every version 50 times on a Tesla T4. **For 11 of the 14, the output was right every single time.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/dropped-dark.png">
  <img src="docs/img/dropped-light.png" width="860" alt="Fourteen dropped barriers. The output test on the T4 notices 3 of them. The race check notices all 14.">
</picture>

The other three are the ones before a matrix multiply reads its tiles. Even those are not certain: in [an earlier session](kaggle/results/earlier-session.json) one of them still gave the right output in 2 of 50 runs.

## Three checks, and you need all of them

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/checks-dark.gif">
  <img src="docs/img/checks-light.gif" width="860" alt="Planted bugs. The race check catches a dropped barrier. The output check catches a loop that stops a tile early and a mask that is off by one. Only the guard areas catch a store without a mask. A write 1 GiB past the end shows in the output and the guards.">
</picture>

- **Output:** compare with the right answer. Outputs start with a marker value, so cells that were never written show up. If the file gives no right answer, the reference is only the compiler's own first stage. That finds compiler bugs, but not a mistake in the kernel.
- **Guard areas:** 32 KB of known values on both sides of every array. If they change, the kernel wrote outside.
- **Races:** two threads, the same address, at least one write, no barrier in between. Two threads that write the same value are only a note. Two programs that touch the same output cell are reported too.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/stages-dark.gif">
  <img src="docs/img/stages-light.gif" width="860" alt="One line of softmax goes through four stages: Python, Block IR, Thread IR and PTX. A barrier appears in Thread IR and becomes bar.sync in PTX.">
</picture>

<sub>Shortened. `explain examples/softmax.py --full` prints every line.</sub>

A tile is shared out so that element `e` belongs to thread `e % T`. When a thread needs an element that it does not own, the owner writes it to shared memory, everyone waits at a barrier, and the thread reads it.

**Barriers are not placed by hand.** The compiler remembers what was touched since the last barrier and adds a new one only when there is a conflict. Loops have a trap: the writes of the next round can overtake the reads of this round, so sometimes a loop needs one more barrier at its end. `check examples/matmul.py --drop-barrier 1` shows the race that appears without it.

You can look at every step yourself:

```bash
uv run python -m tiny_triton explain examples/vector_add.py
```
```text
  12      mask = offsets < n
        block   %mask: i1[256] = lt type=i32 %offsets, %n
        thread  %mask: i1 = lt type=i32 %offsets, %n
        thread  %mask.1: i1 = lt type=i32 %offsets.1, %n
        ptx     setp.lt.s32 %p0, %r4, %r0;
        ptx     setp.lt.s32 %p1, %r6, %r0;
```

## Next to real Triton

The files in [`examples/`](examples) also run under real Triton when only the two import lines change. I ran them in both on the same T4, and all outputs were right in both. Then I let a script write random kernels, with loops, reductions, broadcasts and matrix multiplies:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/score-dark.png">
  <img src="docs/img/score-light.png" width="860" alt="200 random kernels give the same bits as real Triton, 0 do not.">
</picture>

It is slower than Triton in every case, by 1.1 to 2.3 times:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.png">
  <img src="docs/img/speed-light.png" width="860" alt="Time per launch for six kernels. tiny-triton is slower than Triton by 1.1 to 2.3 times.">
</picture>

<sub>Median of 100 launches, 4 warps, float32. The GPU was warmed up first and both took turns. Tesla T4, driver 580.178.04, Triton 3.6.0, torch 2.11.0+cu130. This is one session, and times on Kaggle move from session to session.</sub>

<details>
<summary>The numbers as tables</summary>

| Kernel | Size | Tile | tiny-triton | Triton | Slower by |
|---|---|---|---|---|---|
| vector add | 16,777,216 | 1024 | 0.92 ms | 0.86 ms | 1.1x |
| softmax | 4096 x 1024 | 1 x 1024 | 0.37 ms | 0.16 ms | 2.3x |
| softmax | 4096 x 1024 | 4 x 1024 | 0.23 ms | 0.17 ms | 1.4x |
| matmul | 1024 x 1024 x 1024 | 32 x 32 x 32 | 1.42 ms | 1.14 ms | 1.2x |
| matmul | 1024 x 1024 x 1024 | 64 x 64 x 16 | 1.20 ms | 0.68 ms | 1.8x |
| attention | 4096 queries, 128 keys, 64 wide | 8 x 128 x 32 | 0.47 ms | 0.22 ms | 2.1x |

| Barrier that was dropped | Wrong output on the T4 |
|---|---|
| matmul, barrier 0 | 50 of 50 runs |
| attention, barrier 0 | 50 of 50 runs |
| attention, barrier 6 | 50 of 50 runs |
| the other 11 | 0 of 50 runs |

All of them come from [`kaggle/results/results.json`](kaggle/results/results.json). `scripts/table.py` prints these tables from it.

</details>

## The ping-pong bug, in small

My earlier project found a bug in Triton. Its ping-pong schedule lets one half of the threads run a barrier ahead of the other half. That is safe as long as the loop has only the barriers that the schedule planned for.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pingpong-dark.gif">
  <img src="docs/img/pingpong-light.gif" width="860" alt="As planned, half 1 runs one barrier ahead of half 2 and they never touch shared memory in the same step. With a rounding step in the loop, half 1 already uses the scales while half 2 is still writing them.">
</picture>

[`demos/pingpong.py`](demos/pingpong.py) is a small model of it. The schedule alone is fine, and the rounding step alone is fine. Together:

```bash
uv run python demos/pingpong.py
```
```text
ping-pong on   rounding step on
RACE  read after write in shared memory, byte 384
      thread 32 writes   pingpong.py:30   v = x[(i + 1) * 64 + t]; scale[t] = abs(v)      # rounding, part 1
      thread 0  reads    pingpong.py:31   v = v / max(scale)          # rounding, part 2: reads all scales
      no barrier between them. The output is still right here, so an output test can miss this.
```

"Here" means in the interpreter, where all threads move at the same speed. On the T4 this version was wrong in 50 of 50 runs. It is a model of the schedule, not of the machine code in the post.

## What is here

| Folder | What |
|---|---|
| [`tiny_triton/`](tiny_triton) | The compiler, both interpreters and the race check. 1,499 lines without blanks and comments |
| [`examples/`](examples) | Vector add, softmax, matmul and a small attention head |
| [`demos/`](demos) | The ping-pong bug, in small |
| [`tests/`](tests) | 429 tests for a laptop, 284 for a GPU. They break kernels on purpose, write random ones, and run the PTX text in a small simulator |
| [`kaggle/`](kaggle) | Packs everything into one script for a free T4, and the results |
| [`docs/figures/`](docs/figures) | The source of the pictures above |

A kernel can run in three ways that have to agree: whole tiles in numpy, thread by thread in Python, and PTX on a GPU.

```bash
uv run pytest -n auto
```

## What it supports

`float32` and `int32` arrays, int and float scalars, `tl.constexpr`, `program_id`, `arange`, `load` and `store` with `mask`, `+ - * /`, comparisons, `&`, `exp`, `log`, `sqrt`, `abs`, `maximum`, `minimum`, `where`, `sum`, `max`, `zeros`, `full`, `dot`, `[:, None]`, and `for` over `range`.

**Not supported:** function calls inside kernels, `if` on runtime values, 16-bit floats, atomics, async copies, tensor cores and more than one GPU. Unsupported code stops with the source line and a sentence on what to do.

## What the check can't tell you

- **That a kernel is correct.** It only finds what happens with the inputs and sizes you run.
- **Small rounding against a bug, when a sum almost cancels out.** Then a correct kernel can fail. The limit is 1e-5 relative, with a little on top.
- **Undefined values behind `tl.max`.** It ignores NaN, so it can hide that a masked load without `other=` gave undefined values.
- **`tl.log` very close to 1, on a GPU.** There the instruction itself is less exact than the limit.

## Related work

[MoonshotAI/minitriton](https://github.com/MoonshotAI/minitriton), [HadXu/minitriton](https://github.com/HadXu/minitriton) and [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles). And of course [Triton](https://github.com/triton-lang/triton) itself.

---

<sub>By [Manpreet Singh](https://github.com/DevManpreet5). The work was done with Claude Code.</sub>
