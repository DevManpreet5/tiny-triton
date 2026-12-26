"""One small attention head: softmax(Q @ K^T / sqrt(D)) @ V. Uses everything at once: loops, dot, max, exp and sum.

Each program computes QT rows of the output. The first loop fills one tile of scores for all keys, so the number of
keys can be at most KT.
"""

import numpy as np

import tiny_triton as triton
import tiny_triton.language as tl


@triton.jit
def attention(q_ptr, k_ptr, v_ptr, out_ptr, queries, keys, D, QT: tl.constexpr, KT: tl.constexpr, DT: tl.constexpr):
    row = (tl.program_id(0) * QT + tl.arange(0, QT))[:, None]
    key = tl.arange(0, KT)
    scores = tl.zeros((QT, KT), dtype=tl.float32)
    for start in range(0, D, DT):
        d = start + tl.arange(0, DT)
        q = tl.load(q_ptr + row * D + d[None, :], mask=(row < queries) & (d[None, :] < D), other=0.0)
        k = tl.load(k_ptr + key[None, :] * D + d[:, None], mask=(key[None, :] < keys) & (d[:, None] < D), other=0.0)
        scores += tl.dot(q, k)
    scores = tl.where(key[None, :] < keys, scores / tl.sqrt(D * 1.0), -float("inf"))
    scores = tl.exp(scores - tl.max(scores, axis=1)[:, None])
    scores = scores / tl.sum(scores, axis=1)[:, None]
    for start in range(0, D, DT):
        d = start + tl.arange(0, DT)
        v = tl.load(v_ptr + key[:, None] * D + d[None, :], mask=(key[:, None] < keys) & (d[None, :] < D), other=0.0)
        out = tl.dot(scores, v)
        tl.store(out_ptr + row * D + d[None, :], out, mask=(row < queries) & (d[None, :] < D))


def case(queries=20, keys=50, d=40, qt=16, kt=64, dt=32):
    """Inputs, launch settings and the right answer, all in numpy."""
    rng = np.random.default_rng(0)
    q, k, v = (rng.normal(size=(n, d)).astype(np.float32) for n in (queries, keys, keys))
    scores = q.astype(np.float64) @ k.T.astype(np.float64) / np.sqrt(d)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    args = dict(q_ptr=q, k_ptr=k, v_ptr=v, out_ptr=np.zeros_like(q), queries=queries, keys=keys, D=d)
    args |= dict(QT=qt, KT=kt, DT=dt)
    grid = (triton.cdiv(queries, qt),)
    return dict(kernel=attention, grid=grid, args=args, expected=dict(out_ptr=weights @ v))
