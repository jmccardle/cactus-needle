"""Round 2 attribution: the cost is not in the novel pieces and not in bandwidth.

bench_ablate.py ruled out HadamardMLP, Sinkhorn and engram (each <1% of the
34.6 ms step). bench_roofline.py ruled out DRAM bandwidth (141 MB of streamed f32
is 2.77 ms at this box's 51 GB/s, 12.5x under the measured step). So the step is
spending its time either in the ordinary attention block or in per-op overhead.

  full     baseline
  attn0    _attn_cached -> zeros: removes q/k/v/gate/out (1.05 M MAC/layer) and
           the attention itself, leaving norms, mHC, engram and the lm_head
  block0   _block_cached -> zeros: removes the whole transformer block, leaving
           only the mHC lane machinery, engram, embedding and lm_head

Also reports the single-core figure, because XLA CPU will not partition a 512x512
matvec across 12 threads -- if the step is really streaming weights through one
core, `taskset -c 0` will barely change it.
"""
import time

import numpy as np

import run_forward

import jax
import jax.numpy as jnp
from needle.model import decode as nd

PROMPT = "What is the capital of France?"
PAD_TO, MAX_LEN, WARM, STEPS = 64, 192, 3, 25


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

    pos, lat = n, []
    for i in range(WARM + STEPS):
        hist[0, pos] = 24; hv[0, pos] = True; kvalid[0, pos] = True
        t0 = time.perf_counter()
        logits, kc, vc = fwd(params, dcfg, jnp.asarray([[24]], jnp.int32), kc, vc,
                             jnp.asarray(pos, jnp.int32), cos, sin, jnp.asarray(kvalid),
                             hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
        logits.block_until_ready()
        dt = time.perf_counter() - t0
        pos += 1
        if i >= WARM:
            lat.append(dt)
    ms = float(np.median(lat)) * 1000
    print(f"  {label:<8} {ms:8.2f} ms/token", flush=True)
    return ms


def main():
    params, config, cfg, tok = run_forward.load_all()
    params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params)
    dcfg = nd.decode_cfg(config, 0)

    print(f"=== decode attribution, {len(jax.devices())} device, "
          f"{jax.local_device_count()} local ===")
    base = time_decode(params, config, dcfg, tok, "full")

    orig_attn, orig_block = nd._attn_cached, nd._block_cached

    def attn0(x, lp, kcl, vcl, pos, cos_s, sin_s, cfg, key_valid, flash=False, sink=None):
        return jnp.zeros_like(x), kcl, vcl
    nd._attn_cached = attn0
    t_attn = time_decode(params, config, dcfg, tok, "attn0")
    nd._attn_cached = orig_attn

    def block0(x, lp, kcl, vcl, pos, cos_s, sin_s, cfg, key_valid, flash=False, sink=None):
        return jnp.zeros_like(x), kcl, vcl
    nd._block_cached = block0
    t_block = time_decode(params, config, dcfg, tok, "block0")
    nd._block_cached = orig_block

    print("\n=== attribution ===")
    for label, t in [("attention block (5 proj + attn)", base - t_attn),
                     ("whole transformer block", base - t_block),
                     ("everything outside the block", t_block)]:
        print(f"  {label:<32} {t:7.2f} ms  ({100*t/base:5.1f}%)")


if __name__ == "__main__":
    main()
