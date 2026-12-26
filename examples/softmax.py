"""Softmax over the last axis. Each program works on several rows, so `m` and `s` are tiles, not single numbers."""

import numpy as np

import tiny_triton as triton
import tiny_triton.language as tl


@triton.jit
def softmax(x_ptr, y_ptr, rows, cols, ROWS: tl.constexpr, COLS: tl.constexpr):
    row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS))[:, None]
    col = tl.arange(0, COLS)[None, :]
    mask = (row < rows) & (col < cols)
    x = tl.load(x_ptr + row * cols + col, mask=mask, other=-float("inf"))
    m = tl.max(x, axis=1)
    x = x - m[:, None]
    e = tl.exp(x)
    s = tl.sum(e, axis=1)
    y = e / s[:, None]
    tl.store(y_ptr + row * cols + col, y, mask=mask)


def case(rows=10, cols=100, tile_rows=4, tile_cols=128):
    """Inputs, launch settings and the right answer, all in numpy."""
    x = np.random.default_rng(0).normal(size=(rows, cols)).astype(np.float32) * 3
    e = np.exp(x.astype(np.float64) - x.max(axis=1, keepdims=True))
    args = dict(x_ptr=x, y_ptr=np.zeros_like(x), rows=rows, cols=cols, ROWS=tile_rows, COLS=tile_cols)
    grid = (triton.cdiv(rows, tile_rows),)
    return dict(kernel=softmax, grid=grid, args=args, expected=dict(y_ptr=e / e.sum(axis=1, keepdims=True)))
