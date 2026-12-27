<img src="docs/img/hero.gif" width="100%" alt="The words tiny-triton, written by dots that light up one by one. A line sweeps over them. Then the dot of the i turns red, with the label: read before write.">

### Spot the bug

One thread of a softmax, in the middle of the kernel. `m` holds the largest value of each row.

```text
st type=f32 space=shared offset=2048 %i.16, %m, %active      ; my m goes to shared memory
%m.2: f32 = ld space=shared offset=2048 %smem, None, None    ; somebody's m comes back
%x.4: f32 = sub %x, %m.2
```

I ran this on a Tesla T4 fifty times. The answer was right fifty times. It is still broken.

<details>
<summary><b>What is wrong with it?</b></summary>
<br>

Nobody waits. Another thread may still be writing the value that this one reads. tiny-triton finds that on a laptop:

```bash
uv run python -m tiny_triton check examples/softmax.py --drop-barrier 1
```
```text
RACE  read after write in shared memory, byte 2048
      thread 0  writes   softmax.py:15   m = tl.max(x, axis=1)
      thread 1  reads    softmax.py:16   x = x - m[:, None]
      no barrier between them. The output is still right here, so an output test can miss this.
```

</details>

## So what is this?

A compiler for GPU kernels, small enough to read in an evening. You write a kernel in Triton's own syntax. It comes out as PTX, and the NVIDIA driver runs it. 1,499 lines of Python, one dependency (numpy), no LLVM, no MLIR, no CUDA toolkit.

```python
@triton.jit
def softmax(x_ptr, y_ptr, rows, cols, ROWS: tl.constexpr, COLS: tl.constexpr):
    ...
    m = tl.max(x, axis=1)
    x = x - m[:, None]      # every thread needs all of m, so the compiler adds a barrier here
```

And because it knows every barrier it places, it can also take one away and show you what breaks.

```bash
git clone https://github.com/DevManpreet5/tiny-triton && cd tiny-triton
uv run python -m tiny_triton check examples/softmax.py
```

That is the whole setup. You need [uv](https://docs.astral.sh/uv/), not a GPU.

## 128 threads, one missing line

<img src="docs/img/race.gif" width="100%" alt="Two grids of 128 dots. On the left all threads write, wait for each other and then read. On the right nobody waits, and some threads read a cell that nobody has written yet.">

<sub>A drawing with random timing. Yellow has written, green has read, a red ring has read too early.</sub>

On a real GPU the timing is far more regular, and that is the nasty part. Most of the time the missing line does not show. So I took three kernels with 14 barriers in total, removed one at a time, and ran each version 50 times:

<img src="docs/img/runs.png" width="100%" alt="700 dots, one for each run on a Tesla T4. For 11 of 14 missing barriers all 50 answers were right. For 3 all 50 were wrong. The race check reported all 14.">

**550 of these 700 runs of broken code gave the right answer.** The race check reported all 14, without a GPU. In [another session](kaggle/results/earlier-session.json) one of the three red columns came out right twice, so even those are not safe to test by output.

## X-ray a kernel

`explain` shows what each line of Python turns into, all the way down.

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

| | Sees | Does |
|---|---|---|
| **block** | whole tiles | checks types and shapes, keeps the source line of everything |
| **thread** | one thread | gives element `e` to thread `e % T`, moves the rest through shared memory |
| **ptx** | one instruction | prints it |

Barriers appear in the middle step, and only where they are needed. The compiler keeps track of what was touched since the last one. The hard case is a loop: the next round can write a cell that somebody is still reading in this round. `check examples/matmul.py --drop-barrier 1` takes that barrier away.

## How do I know that it works?

Every kernel runs three times: tile by tile in numpy, thread by thread in Python, and as PTX on a T4. All three have to agree. On top of that:

- **Real Triton as the judge.** A script writes random kernels with loops, reductions, broadcasts and matrix multiplies. I ran 200 of them through tiny-triton and through Triton 3.6.0 on the same T4. All 200 gave the same bits.
- **Bugs on purpose.** The tests drop barriers, drop masks, stop loops early and write past the end. Each one has to be caught, and by the right check: a wrong answer, a damaged guard area around an array, or a race.
- **429 tests on a laptop, 284 on the GPU.** The numbers on this page come from [one results file](kaggle/results/results.json), and a test compares this page with it.

It is not fast. Triton wins every time:

<img src="docs/img/speed.png" width="100%" alt="Time for one launch of six kernels. tiny-triton is slower than Triton by 1.1 to 2.3 times.">

<details>
<summary>Exact numbers and how they were measured</summary>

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

Median of 100 launches, 4 warps, float32, warm GPU, both in turns. Tesla T4, driver 580.178.04, Triton 3.6.0, torch 2.11.0+cu130. One session on Kaggle, and other sessions differ a bit.

</details>

## A bug from the real Triton, rebuilt in 170 lines

My last post was about [a bug I found in Triton](https://devmanpreet5-portfolio.vercel.app/blog2/index.html). One half of the threads runs a barrier ahead of the other half, on purpose, to keep the hardware busy. Then a rounding step brings its own barrier, and the two halves meet at the wrong place. No barrier is missing. They just don't belong together.

[`demos/pingpong.py`](demos/pingpong.py) has the same shape in small. Each part is fine alone. Together:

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

"Here" is the interpreter, where all threads run at the same speed. On the T4 it was wrong 50 times out of 50. This is a model of the schedule, not the machine code from the post.

## Fine print

<details>
<summary>What the language can do</summary>
<br>

`float32` and `int32` arrays, int and float scalars, `tl.constexpr`, `program_id`, `arange`, `load` and `store` with `mask`, `+ - * /`, comparisons, `&`, `exp`, `log`, `sqrt`, `abs`, `maximum`, `minimum`, `where`, `sum`, `max`, `zeros`, `full`, `dot`, `[:, None]`, and `for` over `range`.

Not: function calls inside kernels, `if` on runtime values, 16-bit floats, atomics, async copies, tensor cores, more than one GPU. You get the source line and a sentence on what to do instead.

</details>

<details>
<summary>What the check can miss</summary>
<br>

- It sees only the inputs and sizes that you run. A pass is not a proof.
- Without a right answer in the file, it compares with the first stage of the compiler. That finds compiler bugs, not a mistake in the kernel.
- If a sum almost cancels out, rounding can be larger than the limit of 1e-5, and a correct kernel fails.
- `tl.max` ignores NaN, so it can hide undefined values from a masked load without `other=`.
- On a GPU, `tl.log` very close to 1 is less exact than the limit.

</details>

<details>
<summary>Other small Tritons, and how to run the tests</summary>
<br>

[MoonshotAI/minitriton](https://github.com/MoonshotAI/minitriton) and [HadXu/minitriton](https://github.com/HadXu/minitriton) build small Tritons too. [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles) teaches the language. [Triton](https://github.com/triton-lang/triton) is the real thing.

`uv run pytest -n auto` takes a few seconds. The GPU tests skip themselves when there is no NVIDIA driver. [`kaggle/build.py`](kaggle/build.py) packs everything for a free T4.

</details>
