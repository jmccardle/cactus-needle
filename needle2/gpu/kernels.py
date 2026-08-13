"""Pallas-Triton kernels for Needle 2.

Entered only with a profile in hand. What the profile says (batch 1, fused decode,
RTX 4090, after `_sinkhorn_unrolled` landed):

    kernel                        launches   avg us   total ms   share of GPU
    loop_subtract_fusion_1          46,710     1.37      64.12          27.0%

That one fusion is 519 launches per token: 27 layers x ~19 of the 20 Sinkhorn
iterations. XLA fused each iteration's arithmetic but will not fuse *across*
iterations, because each `index_in_dim` slice is consumed four times and merging
would duplicate the operand chain. So the 4x4 normalisation still costs 0.66 ms of a
2.32 ms token -- 28.5% by ablation, and it does essentially no arithmetic.

A Pallas kernel is the right tool precisely because the work is tiny: all 20
iterations run in registers on 16 floats and the whole thing is one launch. 540
launches per token collapse to 27.

Environment note (`GPU_PORT_NOTES.md`): `pl.pallas_call` defaults to Mosaic GPU, which
emits Hopper TMA (`cp.async.bulk`) and dies on SM 8.9 with "not supported on sm_89".
jaxlib 0.10.2 has no `backend=` kwarg -- selecting Triton is done by passing
`plgpu.CompilerParams`, which is why every call below carries `compiler_params`.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

LANES = 4


def _lse4(x, axis):
    """log-sum-exp over a length-4 axis, max-shifted. Same form as the XLA version."""
    m = jnp.max(x, axis=axis, keepdims=True)
    return m + jnp.log(jnp.sum(jnp.exp(x - m), axis=axis, keepdims=True))


def _sinkhorn_kernel(logit_ref, out_ref, *, iters):
    x = logit_ref[...]
    for _ in range(iters):
        x = x - _lse4(x, -1)
        x = x - _lse4(x, -2)
    out_ref[...] = jnp.exp(x)


@functools.partial(jax.jit, static_argnames=("iters", "block"))
def sinkhorn_pallas(logits, iters=20, block=1):
    """Sinkhorn-Knopp on a batch of 4x4s, all iterations inside one kernel.

    `logits` is (..., 4, 4); the leading dims are flattened to a grid. `block` rows per
    program -- 1 is right for decode (B=S=1, a single 4x4 per layer, where the only
    thing that matters is that there is one launch instead of twenty); larger blocks
    pay off at prefill and at batch, where there are B*S of them.
    """
    if logits.shape[-2:] != (LANES, LANES):
        raise ValueError(f"expected (..., 4, 4), got {logits.shape}")
    lead = logits.shape[:-2]
    n = 1
    for d in lead:
        n *= d
    flat = logits.reshape(n, LANES, LANES)

    # Pad the grid rather than the array: a partial trailing block would read out of
    # bounds, and Triton block shapes must be powers of two.
    grid = (pl.cdiv(n, block),)
    out = pl.pallas_call(
        functools.partial(_sinkhorn_kernel, iters=iters),
        grid=grid,
        in_specs=[pl.BlockSpec((block, LANES, LANES), lambda i: (i, 0, 0))],
        out_specs=pl.BlockSpec((block, LANES, LANES), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct(flat.shape, flat.dtype),
        compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=1),
    )(flat)
    return out.reshape(logits.shape)
