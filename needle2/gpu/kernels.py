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

Backend selection on SM 8.9 (re-verified against installed jax 0.10.2)
---------------------------------------------------------------------
`JAX_PALLAS_USE_MOSAIC_GPU` defaults to **True**, so a bare `pl.pallas_call` goes to
Mosaic GPU, which cannot compile this kernel on this card. The actual error is a
warpgroup-granularity constraint, not the TMA rejection recorded earlier:

    Only copies transferring a number of bytes divisible by the warpgroup size are
    supported. Got bytes=64

64 bytes is one 4x4 f32 tile. Mosaic GPU is built around Hopper warpgroup semantics and
a tile this small does not divide evenly, so the failure is structural for our shape
rather than a missing Ada instruction.

Two ways to reach Triton; this file uses the first because it is local to the call:

  1. pass `plgpu.CompilerParams(...)` -- `pallas_call`'s lowering dispatches directly on
     the params *type* before it ever consults the config flag.
  2. set `JAX_PALLAS_USE_MOSAIC_GPU=0` -- selects Triton process-wide.

Contrary to the "Triton is best-effort / not recommended" guidance circulating for newer
JAX: in **0.10.2**, the version this project is pinned to, the only registered Pallas
deprecations are `jax-pallas-call-mgpu` and `jax-pallas-mgpu-shapes-types` -- both
Mosaic. There is no deprecation on the Triton backend, and it is `pl.pallas_call` +
*Mosaic* that warns ("migrate to plgpu.kernel"). Re-check this before upgrading jax.

The ptxas cliff -- the one real low-level trap here
---------------------------------------------------
The 20 iterations are a Python loop, so the kernel body is fully unrolled and the basic
block grows with `block`. ptxas (invoked `-arch sm_89 --warn-on-spills`) degrades
superlinearly:

    block      1     2     4     8    16    32    256
    compile  0.3s  0.3s  0.3s  0.6s  1.3s  5.3s  7m40s
    speedup  2.0x  2.1x  2.0x  2.1x  1.4x  0.7x  0.07x   (n=256, vs the XLA form)

Runtime collapses at the same point the compile does, which reads as register spilling.
`block=1` is the shipped default and is within ~5% of the best block at every shape the
model uses (n = B*S per layer: 1 at batch-1 decode, 256 at B=256, 512 at prefill S=512).
Numerics are unaffected -- max |diff| vs the XLA form is 1.8e-07..3.6e-07 f32 at *every*
block size, so there is no correctness cliff, only a compile-time one.

This matters much more for a fused attention kernel than it did here: that body is
genuinely large, and raw Triton would not dodge it -- Pallas-Triton and hand-written
Triton lower through the same Triton compiler to the same ptxas.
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
