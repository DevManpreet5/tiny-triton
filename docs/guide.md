# The long version

The [front page](../README.md) shows what tiny-triton does. This page explains it step by step. There is also [a post](https://devmanpreet5-portfolio.vercel.app/blog3/index.html) with interactive figures.

**tiny-triton turns a Python function into a program for an NVIDIA GPU.** It is a small version of [Triton](https://github.com/triton-lang/triton), a language for GPU programs that `torch.compile` uses under the hood. The real one is a large compiler. This one is 1,499 lines of Python, made for learning: small enough to read from start to end.

It does two things:

1. **It compiles.** You write a GPU program in Python, and it runs on an NVIDIA GPU.
2. **It checks.** It runs the same program in a simulator on your laptop, **without a GPU**, and looks for bugs. Above all for one kind that normal tests miss: a thread that reads a value before another thread has written it.

I built it to learn how a GPU compiler works. If you want to know that too, this repo is for you. If you need speed, use the real Triton.

## Try it in one minute

You need [uv](https://docs.astral.sh/uv/), a tool that installs Python packages. This part runs in the simulator, so you don't need a GPU.

```bash
git clone https://github.com/DevManpreet5/tiny-triton && cd tiny-triton
```
```bash
uv run python -m tiny_triton check examples/softmax.py
```
```text
PASS  output right, guard areas untouched, 0 races
```

This compiled a softmax and ran it with 128 simulated threads. `PASS` means three things: the result is the same as in numpy, nothing was written next to the arrays (the "guard areas"), and no two threads got in each other's way (the "races").

## Five words you need

| Word | What it means here |
|---|---|
| **Kernel** | A function that runs on the GPU |
| **Thread** | A GPU runs a kernel with many threads at once, 128 by default here. Each one does a small part of the work |
| **Shared memory** | A small, fast memory where threads leave values for each other |
| **Barrier** | A line that says: wait here until everyone has arrived |
| **PTX** | A kind of assembly language for NVIDIA GPUs. It is what this compiler writes, and the NVIDIA driver turns it into machine code |

## 1. It compiles

This is a complete kernel, [`examples/vector_add.py`](../examples/vector_add.py). It adds two arrays. The GPU starts it many times, and each copy adds one block of 256 numbers:

```python
@triton.jit
def vector_add(x_ptr, y_ptr, z_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)  # its 256 numbers
    mask = offsets < n  # the last block can be longer than the array
    x = tl.load(x_ptr + offsets, mask=mask)  # x_ptr is the address of the array on the GPU
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(z_ptr + offsets, x + y, mask=mask)  # write the sum
```

You say what happens to a whole block. You don't say what each of the 128 threads does. That is the compiler's job, and it gets there in three steps, called block, thread and ptx. `explain` shows them for every line of your code. Here is the line with the mask:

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

- **block:** the line as you meant it: 256 comparisons, "is the offset less than n?" (`lt`).
- **thread:** the same line for one thread. 256 numbers for 128 threads makes 2 for each, so there are two comparisons now.
- **ptx:** the same two comparisons as GPU instructions. `setp.lt` is "less than", and `%r4` is a register.

If one thread needs a number that another thread has, the compiler also adds the shared memory and the barrier for it. You never write a barrier yourself.

## 2. It checks

Now the reason for the second half of this repo. What happens if a barrier is missing?

<img src="img/race.gif" width="100%" alt="Two grids of 128 dots. On the left all threads write, wait for each other and then read. On the right nobody waits, and some threads read a cell that nobody has written yet.">

<sub>A drawing. Yellow: this thread has written its value. Green: it has read a value from another thread. Red ring: it has read too early, before the value was there.</sub>

This is called a **race**. You would expect a wrong result, and a test that fails. But GPU threads run at almost the same speed, so the value is usually there just in time. The test passes, and the bug stays.

I wanted to know how often that happens. I took three kernels with 14 barriers in total. I removed one barrier at a time, which gives 14 broken versions, and ran each of them 50 times on a real GPU:

<img src="img/700-runs.png" width="100%" alt="700 dots, one for each run on a Tesla T4. For 11 of 14 missing barriers all 50 answers were right. For 3 all 50 were wrong. The race check reported all 14.">

**550 of these 700 runs gave the right answer, from code that is broken.** Eleven of the 14 versions never failed once. A test that only looks at the output would let them through.

tiny-triton reports all 14, without a GPU. The simulator writes down which thread touches which memory, and looks for two threads that meet at the same place with no barrier in between. You can try it. The barriers are counted from 0, and this removes number 1 from the softmax:

```bash
uv run python -m tiny_triton check examples/softmax.py --drop-barrier 1
```
```text
RACE  read after write in shared memory, byte 2048
      thread 0  writes   softmax.py:15   m = tl.max(x, axis=1)
      thread 1  reads    softmax.py:16   x = x - m[:, None]
      no barrier between them. The output is still right here, so an output test can miss this.
```

Read it like this: thread 0 writes `m`, thread 1 reads it, and nothing makes thread 1 wait.

## Does it really work?

**I compared it with the real Triton.** The kernels in [`examples/`](../examples) run in both, you only change the two import lines at the top. [A script](../tests/kernels.py) also wrote 200 random kernels, and I ran them in both on the same GPU, a Tesla T4. All 200 results were identical, down to the last bit.

**It is slower than Triton, by 1.1 to 2.3 times:**

<img src="img/speed.png" width="100%" alt="Time for one launch of six kernels. tiny-triton is slower than Triton by 1.1 to 2.3 times.">

<details>
<summary>Exact numbers, and how I measured them</summary>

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

Median of 100 launches, 4 warps, float32. The GPU was warm and both took turns. Tesla T4, driver 580.178.04, Triton 3.6.0, torch 2.11.0+cu130. This is one session on Kaggle. In [another one](../kaggle/results/earlier-session.json), attention without barrier 0 was right in 2 of 50 runs. Everything comes from [`kaggle/results/results.json`](../kaggle/results/results.json).

</details>

## Read the code

Start at the top. Each file is one step, and hands its result to the next.

| File | What it does |
|---|---|
| [`frontend.py`](../tiny_triton/frontend.py) | Reads your Python function |
| [`lower.py`](../tiny_triton/lower.py) | Splits the work between the threads, and adds shared memory and barriers. The heart of the compiler |
| [`ptx.py`](../tiny_triton/ptx.py) | Writes PTX |
| [`runtime.py`](../tiny_triton/runtime.py) | Gives the PTX to the NVIDIA driver and starts it |
| [`interp.py`](../tiny_triton/interp.py) | The simulator and the race check |

Next to them: [`examples/`](../examples) has four kernels, from adding two arrays to a small attention layer. [`tests/`](../tests) has 429 tests for a laptop and 284 for a GPU. Many of them break a kernel on purpose and make sure that the check notices.

<details>
<summary><b>Extra: a bug from the real Triton, rebuilt in small</b></summary>
<br>

Before this project I found [a bug in Triton](https://devmanpreet5-portfolio.vercel.app/blog2/index.html). To keep the hardware busy, Triton can let one half of the threads run a barrier ahead of the other half. If another step in the loop brings its own barrier, the two halves meet at the wrong place. No barrier is missing, they just don't belong together.

[`demos/pingpong.py`](../demos/pingpong.py) is a small model of that. Each part is fine alone. Together:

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

"Here" is the simulator, where all threads run at the same speed. On the T4 it was wrong in 50 of 50 runs.

</details>

<details>
<summary><b>What the language supports</b></summary>
<br>

`float32` and `int32` arrays, int and float arguments, `tl.constexpr`, `program_id`, `arange`, `load` and `store` with `mask`, `+ - * /`, comparisons, `&`, `exp`, `log`, `sqrt`, `abs`, `maximum`, `minimum`, `where`, `sum`, `max`, `zeros`, `full`, `dot`, `[:, None]`, and `for` over `range`.

Not supported: function calls inside kernels, `if` on values that are only known on the GPU, 16-bit floats, atomics, async copies, tensor cores, more than one GPU. You get the line and a sentence on what to do instead.

</details>

<details>
<summary><b>What the check can miss</b></summary>
<br>

- It sees only the inputs and sizes that you run. A pass is not a proof.
- Without a right answer to compare with, it can find mistakes of the compiler, but not a mistake in your kernel. The examples all bring one.
- Results may differ from the right answer by a relative 1e-5, because floats get rounded. If a sum almost cancels out, the rounding can be larger, and a correct kernel fails.
- `tl.max` ignores NaN, so it can hide undefined values from a masked load without `other=`.
- On a GPU, `tl.log` very close to 1 is less exact than that.

</details>

<details>
<summary><b>Run the tests, and other small Tritons</b></summary>
<br>

`uv run pytest -n auto` takes a few seconds. The GPU tests skip themselves when there is no NVIDIA driver. [`kaggle/build.py`](../kaggle/build.py) packs everything into one script for a free GPU on Kaggle.

[MoonshotAI/minitriton](https://github.com/MoonshotAI/minitriton) and [HadXu/minitriton](https://github.com/HadXu/minitriton) are small Tritons too. [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles) teaches the language.

</details>
