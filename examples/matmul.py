"""C = A @ B, tile by tile. The loop walks along K and adds up one small dot product for each step."""

import numpy as np

import tiny_triton as triton
import tiny_triton.language as tl


@triton.jit
def matmul(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = (tl.program_id(0) * BM + tl.arange(0, BM))[:, None]
    col = (tl.program_id(1) * BN + tl.arange(0, BN))[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        a = tl.load(a_ptr + row * K + k[None, :], mask=(row < M) & (k[None, :] < K), other=0.0)
        b = tl.load(b_ptr + k[:, None] * N + col, mask=(k[:, None] < K) & (col < N), other=0.0)
        acc += tl.dot(a, b)
    tl.store(c_ptr + row * N + col, acc, mask=(row < M) & (col < N))


def case(m=40, n=37, k=50, bm=32, bn=32, bk=16):
    """Inputs, launch settings and the right answer, all in numpy."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(m, k)).astype(np.float32)
    b = rng.normal(size=(k, n)).astype(np.float32)
    args = dict(a_ptr=a, b_ptr=b, c_ptr=np.zeros((m, n), np.float32), M=m, N=n, K=k, BM=bm, BN=bn, BK=bk)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    return dict(kernel=matmul, grid=grid, args=args, expected=dict(c_ptr=a.astype(np.float64) @ b.astype(np.float64)))
