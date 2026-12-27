<img src="docs/img/banner.gif" width="100%" alt="The words tiny-triton, written by dots that light up one by one. Below: Python in, GPU program out. In 1,499 lines. And a detector for the bug your tests don't see.">

<br>

<h3 align="center">Write a function in Python. Run it on an NVIDIA GPU.</h3>

<p align="center">
tiny-triton is a compiler that is small enough to understand.<br>
It is <a href="https://github.com/triton-lang/triton">Triton</a>, the language that <code>torch.compile</code> uses for GPU code, rebuilt from scratch to see how it works.
</p>

<p align="center">
  <a href="https://devmanpreet5-portfolio.vercel.app/blog3/index.html"><b>Read the post: I rebuilt Triton to see where the barriers come from</b></a><br>
  <sub>11 minutes, with figures you can play with</sub>
</p>

<br>

<img src="docs/img/compile.gif" width="100%" alt="On the left a softmax in Python. Line by line it passes through 128 threads and comes out on the right as GPU instructions. The barriers, bar.sync, stand out in green.">

You describe the work for a whole block of numbers. The compiler splits it between 128 threads, and adds a **barrier** wherever threads have to wait for each other.

<br>

## The bug you can't see

Forget one barrier, and some threads read a value that nobody has written yet.

<img src="docs/img/race.gif" width="100%" alt="Two grids of 128 dots. On the left all threads write, wait for each other and then read. On the right nobody waits, and some threads, drawn as red rings, read too early.">

The strange part: on a real GPU, the answer is usually right anyway. The threads get lucky. Your tests pass, and the bug ships.

<img src="docs/img/700-runs.png" width="100%" alt="550 of 700 broken runs gave the right answer. Each dot is one run on a real GPU with one barrier missing. For 11 of 14 missing barriers every answer was right. tiny-triton caught all 14 on a laptop.">

So tiny-triton simulates every thread on your laptop and watches who touches what. It finds the missing barrier, and names the two lines of your code. **No GPU needed.**

<br>

<img src="docs/img/numbers.png" width="100%" alt="1,499 lines of Python for the whole compiler. 200 of 200 random kernels match Triton bit for bit. 14 of 14 missing barriers found without a GPU. 1.1 to 2.3 times slower than Triton, it is for learning.">

<br>

## See it yourself

Take a barrier out of a softmax and watch it get caught:

```bash
git clone https://github.com/DevManpreet5/tiny-triton && cd tiny-triton
uv run python -m tiny_triton check examples/softmax.py --drop-barrier 1
```

<br>

<p align="center">
  <a href="https://devmanpreet5-portfolio.vercel.app/blog3/index.html"><b>The post</b></a> &nbsp;·&nbsp;
  <a href="docs/guide.md"><b>How it works, step by step</b></a> &nbsp;·&nbsp;
  <a href="examples">Example kernels</a> &nbsp;·&nbsp;
  <a href="tiny_triton/lower.py">The heart of the compiler</a> &nbsp;·&nbsp;
  <a href="https://devmanpreet5-portfolio.vercel.app/blog2/index.html">The bug that started it</a>
</p>
