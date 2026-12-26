"""z = x + y. The mask keeps the last program inside the arrays."""

import numpy as np

import tiny_triton as triton
import tiny_triton.language as tl


@triton.jit
def vector_add(x_ptr, y_ptr, z_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(z_ptr + offsets, x + y, mask=mask)


def case(n=1000, block=256):
    """Inputs, launch settings and the right answer, all in numpy."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(2, n)).astype(np.float32)
    args = dict(x_ptr=x, y_ptr=y, z_ptr=np.zeros_like(x), n=n, BLOCK=block)
    return dict(kernel=vector_add, grid=(triton.cdiv(n, block),), args=args, expected=dict(z_ptr=x + y))
