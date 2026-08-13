"""Where the 34.6 ms actually goes: scale the two axes and watch.

Every component ablation came back ~0% (bench_ablate, bench_attrib2), the DRAM
roofline says 2.77 ms, and the jit dispatch floor is 0.22 ms. So the cost is
spread over the graph rather than sitting in any one place -- XLA's own cost
analysis says the step touches 609 MB to do 137 MFLOP (0.22 FLOP/byte) across
3715 fusion nodes, i.e. 4.3x more traffic than the weights themselves.

Two axes distinguish the remaining stories:

  num_layers   scales everything inside the layer loop (mHC, block, KV update)
  max_len      scales only the KV cache and the attention window

A flat num_layers curve would mean the cost is outside the loop (embedding,
lm_head, engram). A steep max_len curve would mean it is KV cache plumbing --
the cache is a (L, 1, 4, max_len, 64) array that crosses the jit boundary and is
rebuilt with jnp.stack every step, which is exactly the kind of thing that turns
into hundreds of MB of copies.
"""
import time

import numpy as np

import run_forward

import jax
import jax.numpy as jnp
from needle.model import decode as nd

PROMPT = "What is the capital of France?"
WARM, STEPS = 3, 20


def time_decode(params, config, dcfg, tok, max_len, pad_to=48):
    head_dim = config.d_model // config.num_heads
    fwd = jax.jit(nd._forward_cached, static_argnums=(1, 9))
    ids = tok.encode(run_forward.chat_prompt(PROMPT))[:pad_to]
    n = len(ids)
    padded = ids + [0] * (pad_to - n)
    cos, sin = nd.precompute_rope_freqs(head_dim, max_len, config.rope_theta)
    shape_cfg = config.replace(num_layers=dcfg.num_layers) \
        if hasattr(config, "replace") else config
    kc, vc = nd.init_kv_cache(shape_cfg, 1, max_len)
    hist = np.zeros((1, max_len), np.int32); hist[0, :n] = ids
    hv = np.zeros((1, max_len), bool); hv[0, :n] = True
    kvalid = np.zeros((1, max_len), bool); kvalid[0, :n] = True

    out = fwd(params, dcfg, jnp.asarray([padded], jnp.int32), kc, vc,
              jnp.asarray(0, jnp.int32), cos, sin, jnp.asarray(kvalid),
              hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
    jax.block_until_ready(out)
    _, kc, vc = out

    pos, lat = n, []
    for i in range(WARM + STEPS):
        hist[0, pos] = 24; hv[0, pos] = True; kvalid[0, pos] = True
        t0 = time.perf_counter()
        logits, kc, vc = fwd(params, dcfg, jnp.asarray([[24]], jnp.int32), kc, vc,
                             jnp.asarray(pos, jnp.int32), cos, sin, jnp.asarray(kvalid),
                             hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
        logits.block_until_ready()
        lat.append(time.perf_counter() - t0)
        pos += 1
        if pos >= max_len - 1:
            pos = n
    return float(np.median(lat[WARM:])) * 1000


def main():
    params, config, cfg, tok = run_forward.load_all()
    params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params)
    base = nd.decode_cfg(config, 0)

    print("=== vs num_layers (max_len 192) ===", flush=True)
    prev = None
    for L in (1, 3, 9, 27):
        d = base._replace(num_layers=L,
                          engram_layers=tuple(x for x in base.engram_layers if x < L))
        ms = time_decode(params, config, d, tok, 192)
        per = f"{ms/L:6.2f} ms/layer" if L else ""
        print(f"  L={L:3d}   {ms:8.2f} ms/token   {per}", flush=True)
        prev = ms

    print("\n=== vs max_len (27 layers) ===", flush=True)
    for M in (96, 192, 384, 768):
        ms = time_decode(params, config, base, tok, M)
        print(f"  max_len={M:4d}   {ms:8.2f} ms/token", flush=True)


if __name__ == "__main__":
    main()
