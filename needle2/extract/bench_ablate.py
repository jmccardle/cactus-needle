"""Attribute Needle 2's 33.76 ms/token decode step to its architectural pieces.

The point is to decide *where* a CUDA port should spend effort, so each ablation
is either (a) the actual optimisation we would apply, or (b) an upper bound on
what removing a component could buy.

  full     baseline, matches bench_decode_speed.py
  fwht     HadamardMLP's two dense 512x512 Walsh matmuls -> in-place butterfly
           (this is the real optimisation -- fast-hadamard-transform / HadaCore
           do exactly this on GPU; 512*log2(512)=4608 adds vs 262144 MACs)
  hada0    HadamardMLP -> identity (upper bound on the whole MLP)
  sk1      Sinkhorn-Knopp 20 iters -> 1 (mHC-lite's claim, arXiv 2601.05732)
  sk0      Sinkhorn -> plain exp, 0 iters (upper bound on the projection)
  noeng    engram sites disabled (upper bound on the hashed-memory branch)

Ablations are numerics-breaking on purpose; only wall-clock is read off. `fwht`
is the exception -- it is checked against the dense Walsh matrix first, so its
timing is a legitimate optimised-variant measurement rather than a deletion.
"""
import math
import time

import numpy as np

import run_forward

import jax
import jax.numpy as jnp
from needle.model import decode as nd
from needle.model.architecture import _walsh_matrix

PROMPT = "What is the capital of France?"
PAD_TO = 64
MAX_LEN = 192
WARM = 3
STEPS = 25


def fwht(z):
    """Sylvester-ordered fast Walsh-Hadamard transform, normalised by 1/sqrt(n)."""
    n = z.shape[-1]
    lead = z.shape[:-1]
    h = 1
    while h < n:
        y = z.reshape(*lead, n // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        z = jnp.stack([a + b, a - b], axis=-2).reshape(*lead, n)
        h *= 2
    return z * (1.0 / math.sqrt(n))


def check_fwht():
    x = np.random.default_rng(0).standard_normal((2, 3, 512)).astype(np.float32)
    ref = jnp.asarray(x) @ _walsh_matrix(512)
    got = fwht(jnp.asarray(x))
    err = float(jnp.max(jnp.abs(ref - got)) / jnp.max(jnp.abs(ref)))
    print(f"fwht vs dense Walsh: max rel err {err:.3e}")
    assert err < 1e-5, "butterfly ordering does not match _walsh_matrix"


def hadamard_fwht(z, d1, d2, d3, d_model):
    n = 1 << (d_model - 1).bit_length()
    pad = n - d_model
    if pad:
        z = jnp.pad(z, ((0, 0), (0, 0), (0, pad)))
    z = fwht(d1 * z)
    z = fwht(jax.nn.silu(d2 * z))
    return (d3 * z)[..., :d_model]


def sinkhorn_n(iters):
    def f(logits, iters=iters):
        log_K = logits
        for _ in range(iters):
            log_K = log_K - jax.nn.logsumexp(log_K, axis=-1, keepdims=True)
            log_K = log_K - jax.nn.logsumexp(log_K, axis=-2, keepdims=True)
        return jnp.exp(log_K)
    return f


def time_decode(params, config, dcfg, tok, label):
    head_dim = config.d_model // config.num_heads
    fwd = jax.jit(nd._forward_cached, static_argnums=(1, 9))
    ids = tok.encode(run_forward.chat_prompt(PROMPT))
    n = len(ids)
    padded = ids + [0] * (PAD_TO - n)
    cos, sin = nd.precompute_rope_freqs(head_dim, MAX_LEN, config.rope_theta)
    kc, vc = nd.init_kv_cache(config, 1, MAX_LEN)
    hist = np.zeros((1, MAX_LEN), np.int32); hist[0, :n] = ids
    hv = np.zeros((1, MAX_LEN), bool); hv[0, :n] = True
    kvalid = np.zeros((1, MAX_LEN), bool); kvalid[0, :n] = True

    logits, kc, vc = fwd(params, dcfg, jnp.asarray([padded], jnp.int32), kc, vc,
                         jnp.asarray(0, jnp.int32), cos, sin, jnp.asarray(kvalid),
                         hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
    logits.block_until_ready()

    nxt, pos, lat = 24, n, []
    for i in range(WARM + STEPS):
        hist[0, pos] = nxt; hv[0, pos] = True; kvalid[0, pos] = True
        t0 = time.perf_counter()
        logits, kc, vc = fwd(params, dcfg, jnp.asarray([[nxt]], jnp.int32), kc, vc,
                             jnp.asarray(pos, jnp.int32), cos, sin, jnp.asarray(kvalid),
                             hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
        logits.block_until_ready()
        dt = time.perf_counter() - t0
        pos += 1
        nxt = 24
        if i >= WARM:
            lat.append(dt)
    ms = float(np.median(lat)) * 1000
    print(f"  {label:<8} {ms:8.2f} ms/token")
    return ms


def main():
    check_fwht()
    params, config, cfg, tok = run_forward.load_all()
    params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params)
    dcfg = nd.decode_cfg(config, 0)

    orig_hada, orig_sk = nd._hadamard, nd._sinkhorn
    print(f"\n=== per-token decode cost, JAX {jax.default_backend().upper()}, batch 1 "
          f"(median of {STEPS} steps) ===")
    base = time_decode(params, config, dcfg, tok, "full")

    nd._hadamard = hadamard_fwht
    t_fwht = time_decode(params, config, dcfg, tok, "fwht")
    nd._hadamard = lambda z, d1, d2, d3, d_model: z * 0.0
    t_hada0 = time_decode(params, config, dcfg, tok, "hada0")
    nd._hadamard = orig_hada

    nd._sinkhorn = sinkhorn_n(1)
    t_sk1 = time_decode(params, config, dcfg, tok, "sk1")
    nd._sinkhorn = sinkhorn_n(0)
    t_sk0 = time_decode(params, config, dcfg, tok, "sk0")
    nd._sinkhorn = orig_sk

    noeng = dcfg._replace(engram_layers=())
    t_noeng = time_decode(params, config, dcfg=noeng, tok=tok, label="noeng")

    print("\n=== attribution (share of the 27-layer decode step) ===")
    for label, t in [("HadamardMLP dense->FWHT", base - t_fwht),
                     ("HadamardMLP total", base - t_hada0),
                     ("Sinkhorn iters 20->1", base - t_sk1),
                     ("Sinkhorn total", base - t_sk0),
                     ("engram branch total", base - t_noeng)]:
        print(f"  {label:<26} {t:7.2f} ms  ({100*t/base:5.1f}%)")


if __name__ == "__main__":
    main()
