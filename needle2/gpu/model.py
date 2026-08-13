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
"""
import functools
import math

import jax
import jax.numpy as jnp

from needle.model import decode as nd
from needle.model.architecture import apply_rope, _rms_unit, _sinkhorn  # noqa: F401


# Route `_sinkhorn_unrolled` through the Pallas kernel in `kernels.py`. Off by default:
# it is not bit-identical to the XLA form (f32 last bit, max 6e-08 on the decode shape),
# so it is opt-in and separately gated -- `golden check scan 16 pallas`.
USE_PALLAS_SINKHORN = False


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

    q = (x @ lp["q"]).reshape(B, S, H, hd).transpose(0, 2, 1, 3)
    k = (x @ lp["k"]).reshape(B, S, KV, hd).transpose(0, 2, 1, 3)
    v = (x @ lp["v"]).reshape(B, S, KV, hd).transpose(0, 2, 1, 3)
    q = nd._zcrms(q, lp["qn"])
    k = nd._zcrms(k, lp["kn"])
    q = apply_rope(q, cos_s, sin_s)
    k = apply_rope(k, cos_s, sin_s)

    # Write only the new positions, straight into the carried 5-D array.
    zero = jnp.asarray(0, pos.dtype)
    k_cache = jax.lax.dynamic_update_slice(k_cache, k[None], (i, zero, zero, pos, zero))
    v_cache = jax.lax.dynamic_update_slice(v_cache, v[None], (i, zero, zero, pos, zero))
    k_l = jax.lax.dynamic_index_in_dim(k_cache, i, 0, keepdims=False)
    v_l = jax.lax.dynamic_index_in_dim(v_cache, i, 0, keepdims=False)
    max_len = k_cache.shape[3]

    reps = H // KV
    qg = q.reshape(B, KV, reps, S, hd)
    aw = jnp.einsum("bgrsd,bgld->bgrsl", qg, k_l) / math.sqrt(hd)
    qpos = pos + jnp.arange(S)
    kpos = jnp.arange(max_len)
    causal = (kpos[None, :] <= qpos[:, None])[None]
    if cfg.kv_window:
        recent = (qpos[:, None] - kpos[None, :]) < cfg.kv_window
        causal = causal & recent[None]
    mask = causal if key_valid is None else (causal & key_valid[:, None, :])
    aw = jnp.where(mask[:, None, None, :, :], aw, jnp.finfo(aw.dtype).min)
    aw = jax.nn.softmax(aw, axis=-1)
    out = jnp.einsum("bgrsl,bgld->bgrsd", aw, v_l)
    out = out.reshape(B, H, S, hd).transpose(0, 2, 1, 3).reshape(B, S, cfg.attn_dim)

    out = out * jax.nn.sigmoid(x @ lp["attn_gate_proj"])
    return out @ lp["o"], k_cache, v_cache


def forward_scan(params, cfg, tokens, k_cache, v_cache, pos, cos, sin, key_valid=None,
                 flash=False, hist=None, hist_valid=None, sink=None):
    emb = params["embedding"]["embedding"].astype(jnp.float32)
    x = emb[tokens] * math.sqrt(cfg.d_model)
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

        skip = bx
        hh = nd._zcrms(bx, lp["pre"])
        attn, kc, vc = _attn_5d(hh, lp, kc, vc, i, pos, cos_s, sin_s, cfg, key_valid)
        attn = nd._zcrms(attn, lp["post"])
        y0 = skip + jax.nn.sigmoid(lp["attn_gate"]) * attn
        hh = nd._zcrms(y0, lp["pre_hada"])
        y = y0 + nd._hadamard(hh, lp["hd1"], lp["hd2"], lp["hd3"], cfg.d_model)

        y = y - u
        hpost = 2 * jax.nn.sigmoid(a_post * (nx @ phi_post) + b_post + post_off)
        res = nx @ phi_res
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

    x = jnp.mean(x, axis=2)
    x = nd._zcrms(x, params["stack"]["final_norm"]["scale"])
    return x @ emb.T, k_cache, v_cache
