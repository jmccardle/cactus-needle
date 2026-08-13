"""Needle 2 decode, restructured for the GPU. Drop-in for `decode._forward_cached`.

Same signature, same math, same golden token IDs -- verified by `golden.py`. Three
structural changes, none of which alter the model:

1. **`lax.scan` over the 27 layers** instead of a Python loop. The reference unrolls,
   producing 53,631 HLO instructions / 1,230 fusion nodes on the GPU backend and a 25 s
   compile. Every per-layer weight already carries a leading `L=27` axis (training used
   `nn.scan` with `variable_axes={"params": 0}`), so the layer stack is already in scan
   form; the reference was taking it apart with `[i]` indexing.

   Scan does *not* by itself reduce kernel launches -- the body still runs 27 times. What
   it buys is a ~27x smaller graph, a tractable compile, and an HLO `while`, which is what
   XLA's command-buffer pass can capture as a single CUDA graph.

2. **One 5-D KV cache carried through the scan**, written with a 5-D
   `dynamic_update_slice` at `(i, 0, 0, pos, 0)`. The reference appends per-layer arrays
   to a Python list and returns `jnp.stack(new_k)` (`decode.py:244`), rebuilding the whole
   `(27, B, KV, max_len, hd)` array every step, with no donation, so the old and new caches
   are live simultaneously. That is pure copying and 2x peak memory, and it scales with
   batch.

3. **Engram as a zero-padded `(L, B, S, C)` scan input** rather than a branch on
   `i in (2, 15)`. Correct by construction: at a non-site layer `ek = ev = 0`, so
   `_rms_unit(0) = 0`, the gate einsum is 0, `alpha = sigmoid(0) = 0.5`, and
   `bx = u + 0.5 * 0 = u` -- identical to skipping it. Costs ~7 MFLOP at B=256 (noise) and
   keeps one scan body, one compile, one command buffer. The alternative, a segmented scan
   over (0-1, 2, 3-14, 15, 16-26), gives five of each to save nothing.

Attention is re-derived here rather than reusing `_attn_cached` only because the cache is
5-D; the arithmetic is line-for-line the reference's non-flash branch.

Dtype policy
------------
The compute dtype is read off the weights (`compute_dtype`), so `Decoder(dtype=...)` is
the only knob -- there is no second flag to keep in sync. At f32 every expression below
is bit-identical to what it was before the policy existed; the casts and
`preferred_element_type=` arguments are all no-ops there, which is why the f32 gate is
the regression test for this change.

At bf16 the following stay in f32, because each is a place where 8 mantissa bits
demonstrably is not enough:

  * **every norm reduction** (`_norm`) -- `mean(x**2)` over 512 elements. This is the one
    the reference gets wrong for its own bf16 path: `decode._zcrms` reduces in the input
    dtype (`_rms_unit` already casts, `_zcrms` does not).
  * **Sinkhorn** -- 20 chained normalisations of a 4x4. Falls out for free: its input is
    `nx @ phi_res` and `_rms_unit` returns f32, so the whole chain promotes.
  * **the mHC lane state** -- `x`, the `(B,S,4,512)` scan carry, stays f32 end to end.
    This is the model's only long-lived accumulator and the one place error compounds
    with depth. It is also nearly free to keep: `x` is never an operand of a weight
    GEMM. It feeds `_rms_unit` (f32 already), the `hpre` lane einsum, and the 4x4
    Sinkhorn mix -- all tiny -- and the hand-off into the bf16 GEMMs happens at the
    norms, which cast explicitly. Measured: rounding the carry to bf16 each layer was
    the difference between 17/24 and 23/24 on the gate, for no throughput at all.
  * **attention scores and softmax** -- via `preferred_element_type`, so the QK dot
    accumulates in f32 and the exp/sum never sees bf16.
  * **rope** -- unchanged; `apply_rope` already computes in the cos/sin dtype (f32) and
    casts back on the way out.
  * **the lm_head** -- logits feed a greedy argmax, where a near-tie decides a token.

Engram is f32 by accident rather than by policy: `_engram_kv` multiplies its bf16 table
lookups by an f32 validity mask, so the whole arm promotes. Left alone -- it is 6.8% of
the step and the promotion is in the safe direction.

The KV cache follows the compute dtype (`Decoder(kv_dtype=...)` to override). That is
the point of the exercise at batch: the cache is the dominant read.
"""
import functools
import math
import os

import jax
import jax.numpy as jnp

from needle.model import decode as nd
from needle.model.architecture import apply_rope, _rms_unit, _sinkhorn  # noqa: F401


# Route `_sinkhorn_unrolled` through the Pallas kernel in `kernels.py`.
#
# **On by default.** It collapses 540 launches per token to 27 and is worth 1.31x at
# batch 1 (437 -> 572 tok/s in the right-sized config), 1.14x at B=32, 1.03x at B=256 --
# the shrinking-with-batch profile a launch-bound cost should have.
#
# It is not bit-identical to the XLA form: max deviation 6e-08 on the decode shape, f32
# last bit. That flips exactly one token in the 24-prompt golden set (`plain11` step 17,
# top-2 relative gap 8.8e-04, the narrowest tie in the set), so it is gated separately as
# `golden check scan 16 pallas` and its output-level effect is measured by
# `compare_outputs.py` rather than assumed.
#
# Set NEEDLE2_SINKHORN=xla to get the pure-XLA form back -- an env var rather than an
# argument because the flag is read at trace time, so it has to be settled before any
# Decoder is built. Note `golden.py` sets this global explicitly per arm and therefore
# ignores the default entirely.
# Backend-aware: `sinkhorn_pallas` is Pallas-Triton and exists only on GPU, so the
# default must not turn it on for the CPU reference -- which is the parity oracle and has
# to keep running. An explicit `gm.USE_PALLAS_SINKHORN = True` (what `golden.py` does per
# arm) still overrides this and will fail loudly on CPU, which is the right behaviour.
USE_PALLAS_SINKHORN = (
    os.environ.get("NEEDLE2_SINKHORN", "pallas").lower() == "pallas"
    and jax.default_backend() == "gpu")


def compute_dtype(params):
    """The port's compute dtype is whatever dtype the layer weights arrived in.

    Deriving it instead of passing it keeps `forward_scan`'s signature identical to
    `decode._forward_cached` (the driver seam) and makes it impossible for the weight
    dtype and the activation dtype to disagree.
    """
    return params["stack"]["layers"]["block"]["self_attn"]["q_proj"]["kernel"].dtype


def _norm(x, scale, out_dtype, eps=1e-6):
    """`decode._zcrms` with the reduction forced to f32 and an explicit output dtype.

    The reference reduces in the input dtype. Summing 512 squares in bf16 loses roughly
    the low 3 bits of the result -- and this norm runs 5x per layer on the residual
    path, so the error is not a one-off. The reduction is elementwise-cheap either way;
    only the GEMMs are worth spending precision on.

    `out_dtype` is explicit at every call site so the boundary between the f32 island
    and the bf16 GEMM feeding off it is written down rather than inferred from promotion
    rules.
    """
    xf = x.astype(jnp.float32)
    rms = jnp.sqrt(jnp.mean(xf ** 2, axis=-1, keepdims=True) + eps)
    return ((1.0 + scale.astype(jnp.float32)) * xf / rms).astype(out_dtype)


def _sinkhorn_unrolled(logits, iters=20):
    """Sinkhorn-Knopp on a 4x4, with the length-4 reductions spelled out elementwise.

    Measured (batch 1, fused decode loop, GPU): the reference's log-domain form is
    **37.6% of the whole step** -- 0.934 ms of 2.482 ms, more than all 27 attention
    blocks combined -- despite doing essentially no arithmetic. The cost is structural,
    not numerical: `jax.nn.logsumexp` over a length-4 axis lowers to an HLO *reduce*,
    which is a fusion boundary, so each of the 20 iterations x 2 axes x 27 layers emits
    its own ~1 us kernel. That is 1,080 kernel launches per token for 16 floats of work.
    The nsys trace shows it directly: `input_reduce_fusion_19` and
    `input_reduce_subtract_fusion_16` are 45% of all launches at ~1 us each.

    Writing the same arithmetic over four explicit slices keeps every op elementwise, so
    XLA can fuse the whole chain. Identical algorithm, identical fixed point -- only the
    lowering changes. Gated token-exact at 24/24 twice against `golden_tokens_gpu.json`.
    Worth 13.4% of the batch-1 step.

    Rejected alternative: the linear domain (exp once, then divide by sums) measured
    18% but *fails* the gate outright -- trained `b_res` is large enough that `exp`
    overflows to inf and the first normalisation yields NaN. The log domain is
    load-bearing; that arm diverged at step 0 on multiple prompts.

    Even after the unroll this is 28.5% of the batch-1 step. XLA fuses each iteration
    but not across iterations -- nsys shows `loop_subtract_fusion_1` at 519 launches per
    token, 27 layers x ~19 iterations -- because each slice is consumed four times and
    merging would duplicate the operand chain. Collapsing those 540 launches to 27 is
    what `USE_PALLAS_SINKHORN` is for.
    """
    if USE_PALLAS_SINKHORN:
        from needle2.gpu.kernels import sinkhorn_pallas
        return sinkhorn_pallas(logits, iters=iters)

    def lse(t, axis):
        parts = [jax.lax.index_in_dim(t, j, axis, keepdims=True) for j in range(4)]
        m = functools.reduce(jnp.maximum, parts)
        return m + jnp.log(sum(jnp.exp(p - m) for p in parts))

    log_K = logits
    for _ in range(iters):
        log_K = log_K - lse(log_K, -1)
        log_K = log_K - lse(log_K, -2)
    return jnp.exp(log_K)


def stacked_layer_params(params):
    """The per-layer weights, kept stacked on their leading L axis (no `[i]`)."""
    b = params["stack"]["layers"]["block"]
    sa, ha = b["self_attn"], b["hadamard_mlp"]
    return {
        "pre": b["ZCRMSNorm_0"]["scale"],
        "q": sa["q_proj"]["kernel"], "k": sa["k_proj"]["kernel"],
        "v": sa["v_proj"]["kernel"], "o": sa["out_proj"]["kernel"],
        "attn_gate_proj": sa["gate_proj"]["kernel"],
        "qn": sa["q_norm"]["scale"], "kn": sa["k_norm"]["scale"],
        "post": b["post_attn_norm"]["scale"], "attn_gate": b["attn_gate"],
        "pre_hada": b["pre_hada_norm"]["scale"],
        "hd1": ha["d1"], "hd2": ha["d2"], "hd3": ha["d3"],
    }


def _engram_all(params, cfg, hist, hist_valid, pos, S, B, C):
    """Engram K/V for every layer: (L, B, S, C), zero outside the engram sites."""
    L = cfg.num_layers
    if not cfg.engram_layers:
        z = jnp.zeros((L, B, S, C), jnp.float32)
        return z, z
    ek, ev = nd._engram_kv(params, cfg, hist, hist_valid, pos, S)   # (sites, B, S, C)
    zeros = jnp.zeros((L, B, S, C), ek.dtype)
    idx = jnp.asarray(cfg.engram_layers, jnp.int32)
    return zeros.at[idx].set(ek), zeros.at[idx].set(ev)


def _attn_5d(x, lp, k_cache, v_cache, i, pos, cos_s, sin_s, cfg, key_valid):
    """Reference `_attn_cached` non-flash branch, against a 5-D (L,B,KV,ML,hd) cache."""
    B, S, _ = x.shape
    H, KV = cfg.num_heads, cfg.num_kv_heads
    hd = cfg.attn_dim // H
    dt = x.dtype

    q = (x @ lp["q"]).reshape(B, S, H, hd).transpose(0, 2, 1, 3)
    k = (x @ lp["k"]).reshape(B, S, KV, hd).transpose(0, 2, 1, 3)
    v = (x @ lp["v"]).reshape(B, S, KV, hd).transpose(0, 2, 1, 3)
    q = _norm(q, lp["qn"], dt)
    k = _norm(k, lp["kn"], dt)
    q = apply_rope(q, cos_s, sin_s)      # computes in f32, returns dt
    k = apply_rope(k, cos_s, sin_s)

    # Write only the new positions, straight into the carried 5-D array. The cache keeps
    # its own dtype (`Decoder(kv_dtype=)`), so it can be measured -- and traded off --
    # independently of the compute dtype: at batch the cache is the dominant read, at
    # batch 1 the weights are.
    kvt = k_cache.dtype
    zero = jnp.asarray(0, pos.dtype)
    k_cache = jax.lax.dynamic_update_slice(
        k_cache, k[None].astype(kvt), (i, zero, zero, pos, zero))
    v_cache = jax.lax.dynamic_update_slice(
        v_cache, v[None].astype(kvt), (i, zero, zero, pos, zero))
    k_l = jax.lax.dynamic_index_in_dim(k_cache, i, 0, keepdims=False)
    v_l = jax.lax.dynamic_index_in_dim(v_cache, i, 0, keepdims=False)
    max_len = k_cache.shape[3]

    # `preferred_element_type` is what keeps the scores and the softmax out of bf16:
    # the QK dot accumulates in f32 and stays there through the mask and the exp/sum.
    # At f32 it is the default and this reads exactly as it did before.
    reps = H // KV
    qg = q.reshape(B, KV, reps, S, hd)
    aw = jnp.einsum("bgrsd,bgld->bgrsl", qg, k_l,
                    preferred_element_type=jnp.float32) / math.sqrt(hd)
    qpos = pos + jnp.arange(S)
    kpos = jnp.arange(max_len)
    causal = (kpos[None, :] <= qpos[:, None])[None]
    if cfg.kv_window:
        recent = (qpos[:, None] - kpos[None, :]) < cfg.kv_window
        causal = causal & recent[None]
    mask = causal if key_valid is None else (causal & key_valid[:, None, :])
    aw = jnp.where(mask[:, None, None, :, :], aw, jnp.finfo(aw.dtype).min)
    aw = jax.nn.softmax(aw, axis=-1)
    out = jnp.einsum("bgrsl,bgld->bgrsd", aw.astype(dt), v_l,
                     preferred_element_type=jnp.float32).astype(dt)
    out = out.reshape(B, H, S, hd).transpose(0, 2, 1, 3).reshape(B, S, cfg.attn_dim)

    out = out * jax.nn.sigmoid(x @ lp["attn_gate_proj"])
    return out @ lp["o"], k_cache, v_cache


def forward_scan(params, cfg, tokens, k_cache, v_cache, pos, cos, sin, key_valid=None,
                 flash=False, hist=None, hist_valid=None, sink=None):
    # The reference hardcodes f32 here because the npz it loads is bf16 and it wants an
    # f32 run. We take the dtype from the weights instead, so this is the same f32 cast
    # under `dtype=float32` and a no-op under bf16 -- rather than an up-cast that would
    # quietly promote every GEMM downstream back to f32 and make the stage a no-op.
    dt = compute_dtype(params)
    emb = params["embedding"]["embedding"].astype(dt)
    x = emb[tokens].astype(jnp.float32) * math.sqrt(cfg.d_model)
    B, S = tokens.shape
    n, C, L = cfg.mhc_lanes, cfg.d_model, cfg.num_layers

    cos_s = jax.lax.dynamic_slice_in_dim(cos, pos, S, axis=0)
    sin_s = jax.lax.dynamic_slice_in_dim(sin, pos, S, axis=0)

    h = tokens if hist is None else hist
    hv = jnp.ones(h.shape, bool) if hist_valid is None else hist_valid
    ek_all, ev_all = _engram_all(
        params, cfg, h, hv,
        jnp.asarray(0, jnp.int32) if hist is None else pos, S, B, C)

    hc = nd._mhc(params, cfg)
    lps = stacked_layer_params(params)
    x = jnp.broadcast_to(x[:, :, None, :], (B, S, n, C))

    def body(carry, xs):
        x, kc, vc = carry
        lp, i, ek, ev, a_pre, b_pre, pre_off, phi_pre, \
            a_post, b_post, post_off, phi_post, a_res, b_res, phi_res = xs

        nx = _rms_unit(x.reshape(B, S, n * C))
        hpre = jax.nn.sigmoid(a_pre * (nx @ phi_pre) + b_pre + pre_off)
        u = jnp.einsum("btn,btnc->btc", hpre, x)

        alpha = jax.nn.sigmoid(
            jnp.einsum("btd,btd->bt", _rms_unit(u), _rms_unit(ek)) / math.sqrt(C))
        bx = u + alpha[..., None] * ev

        # `bx` is f32 (it comes off `_rms_unit`/engram); the two norms below are the
        # hand-off points into the bf16 GEMMs and back out.
        skip = bx
        hh = _norm(bx, lp["pre"], dt)
        attn, kc, vc = _attn_5d(hh, lp, kc, vc, i, pos, cos_s, sin_s, cfg, key_valid)
        attn = _norm(attn, lp["post"], jnp.float32)
        y0 = skip + jax.nn.sigmoid(lp["attn_gate"].astype(jnp.float32)) * attn
        hh = _norm(y0, lp["pre_hada"], dt)
        y = y0 + nd._hadamard(hh, lp["hd1"], lp["hd2"], lp["hd3"], cfg.d_model)

        y = y - u
        hpost = 2 * jax.nn.sigmoid(a_post * (nx @ phi_post) + b_post + post_off)
        res = nx @ phi_res
        # `nx` is f32 out of `_rms_unit`, so the gates, `res` and the whole Sinkhorn
        # chain promote to f32 without being asked. The lane mix is forced f32: it is
        # the accumulator that survives all 27 iterations.
        hres = _sinkhorn_unrolled(a_res * res.reshape(B, S, n, n) + b_res)
        x = (jnp.einsum("btij,btjc->btic", hres, x)
             + hpost[..., None] * y[:, :, None, :])
        return (x, kc, vc), None

    # Every mHC term is per-layer (leading L), so all of them ride through xs and scan
    # slices them -- same as the reference's `hc[...][i]`, without materialising the index.
    xs = (lps, jnp.arange(L, dtype=jnp.int32), ek_all, ev_all,
          hc["a_pre"], hc["b_pre"], hc["pre_off"], hc["phi_pre"],
          hc["a_post"], hc["b_post"], hc["post_off"], hc["phi_post"],
          hc["a_res"], hc["b_res"], hc["phi_res"])

    (x, k_cache, v_cache), _ = jax.lax.scan(body, (x, k_cache, v_cache), xs)

    # Logits decide a greedy argmax, so the lm_head accumulates in f32 regardless of the
    # compute dtype -- a near-tie resolved the wrong way is a different token, not a
    # rounding error. At f32 this is `x @ emb.T` unchanged.
    x = jnp.mean(x.astype(jnp.float32), axis=2)
    x = _norm(x, params["stack"]["final_norm"]["scale"], dt)
    return jnp.matmul(x, emb.T, preferred_element_type=jnp.float32), k_cache, v_cache
