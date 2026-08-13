"""Needle 2 decode throughput, comparable to experiments/kv_bench/results.md.

Intended for the CPU backend -- that is what makes the kv_bench comparison meaningful --
but it will run wherever JAX puts it, so the banner reports the backend actually in use.
Do not launch it through `gpu.sh`, which exports `JAX_PLATFORMS=cuda` unconditionally;
GPU decode numbers come from `needle2/gpu/bench_serving.py` instead.

kv_bench measured Needle 1 on the same backend (CPU JAX, greedy, batch 1):
stock 19 gen tok/s, KV-cache 123, KV+jump-forward 196. This measures Needle 2's
KV-cached decode the same way so the two sit on one axis.

Compile discipline: the decode step always has S=1, so it compiles ONCE and every
subsequent step reuses it. Prompts are padded to a single fixed length so the
prefill graph compiles once too -- without that, every distinct prompt length
recompiles a 27-layer graph with engram gathers and Sinkhorn, which dominates
wall-clock and measures XLA rather than the model. (Same trick as the Needle-1
POC's ENC_PAD.) Warmup steps are excluded from the timed region.
"""
import time

import numpy as np

import run_forward

import jax
import jax.numpy as jnp
from needle.model import decode as nd

PROMPT = "What is the capital of France?"
PAD_TO = 64          # fixed prefill length -> one prefill compile
MAX_LEN = 192        # fixed cache size    -> one decode compile
WARM = 3
STEPS = 40


def main():
    params, config, cfg, tok = run_forward.load_all()
    params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params)
    dcfg = nd.decode_cfg(config, 0)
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

    t0 = time.perf_counter()
    logits, kc, vc = fwd(params, dcfg, jnp.asarray([padded], jnp.int32), kc, vc,
                         jnp.asarray(0, jnp.int32), cos, sin,
                         jnp.asarray(kvalid),
                         hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
    logits.block_until_ready()
    t_pre_cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    logits2, _, _ = fwd(params, dcfg, jnp.asarray([padded], jnp.int32),
                        *nd.init_kv_cache(config, 1, MAX_LEN),
                        jnp.asarray(0, jnp.int32), cos, sin, jnp.asarray(kvalid),
                        hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
    logits2.block_until_ready()
    t_pre = time.perf_counter() - t0

    nxt = int(jnp.argmax(logits[0, n - 1]))
    pos = n
    lat = []
    for i in range(WARM + STEPS):
        hist[0, pos] = nxt; hv[0, pos] = True; kvalid[0, pos] = True
        t0 = time.perf_counter()
        logits, kc, vc = fwd(params, dcfg, jnp.asarray([[nxt]], jnp.int32), kc, vc,
                             jnp.asarray(pos, jnp.int32), cos, sin, jnp.asarray(kvalid),
                             hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
        logits.block_until_ready()
        dt = time.perf_counter() - t0
        pos += 1
        nxt = int(jnp.argmax(logits[0, -1]))
        if nxt == 1:
            nxt = 24                      # keep the loop going; we want steady-state timing
        if i >= WARM:
            lat.append(dt)

    lat = np.array(lat)
    # Report the backend actually in use, not the one this file was written for. `gpu.sh`
    # exports JAX_PLATFORMS=cuda unconditionally, so running this through it silently
    # produced GPU numbers under a "JAX CPU" heading.
    backend = jax.default_backend()
    print(f"=== Needle 2, JAX {backend.upper()}, KV-cached, greedy, batch 1 ===")
    print(f"  prefill  ({PAD_TO} tok): {t_pre*1000:8.1f} ms  -> {PAD_TO/t_pre:7.1f} tok/s"
          f"   (cold/compile: {t_pre_cold:.1f} s)")
    print(f"  decode   ({STEPS} steps): {lat.mean()*1000:8.2f} ms/token "
          f"(median {np.median(lat)*1000:.2f})  -> {1/lat.mean():7.1f} tok/s")
    print()
    print("=== reference points, all measured on CPU "
          "(experiments/kv_bench/results.md) ===")
    if backend != "cpu":
        print(f"  !! this run is on {backend}; the rows below are NOT comparable to it.")
        print("     For GPU numbers use needle2/gpu/bench_serving.py.")
    print("  Needle 1, JAX CPU, stock full-buffer      19 tok/s")
    print("  Needle 1, JAX CPU, KV-cache              123 tok/s")
    print("  Needle 1, JAX CPU, KV + jump-forward     196 tok/s")
    print()
    print("=== deployment reference ===")
    print("  Needle 2, shipped C++ binary             540 tok/s  (AVX2, W2A8, `./needle test`)")


if __name__ == "__main__":
    main()
