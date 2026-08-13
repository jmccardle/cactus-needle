"""How many kernels would one decode step launch on a GPU?

The CPU numbers say the step is weight-streaming bound. On a 4090 that constraint
evaporates (141 MB f32 / 1008 GB/s = 0.14 ms), and the binding constraint becomes
the op count: XLA emits one fused kernel per fusion node, each costing ~3-5 us of
launch latency at batch 1. This counts them, so the GPU estimate is grounded in
the actual compiled graph rather than a guess.

Counts are from the CPU backend's optimised HLO -- the GPU backend fuses somewhat
differently, so treat this as the right order of magnitude, not an exact kernel
count. The per-layer breakdown is what matters: it says which construct is
responsible for the op explosion.
"""
import collections
import re

import numpy as np

import run_forward

import jax
import jax.numpy as jnp
from needle.model import decode as nd

MAX_LEN = 192


def main():
    params, config, cfg, tok = run_forward.load_all()
    params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params)
    dcfg = nd.decode_cfg(config, 0)
    head_dim = config.d_model // config.num_heads

    cos, sin = nd.precompute_rope_freqs(head_dim, MAX_LEN, config.rope_theta)
    kc, vc = nd.init_kv_cache(config, 1, MAX_LEN)
    hist = jnp.zeros((1, MAX_LEN), jnp.int32)
    hv = jnp.zeros((1, MAX_LEN), bool)
    kvalid = jnp.zeros((1, MAX_LEN), bool)

    fwd = jax.jit(nd._forward_cached, static_argnums=(1, 9))
    lowered = fwd.lower(params, dcfg, jnp.zeros((1, 1), jnp.int32), kc, vc,
                        jnp.asarray(0, jnp.int32), cos, sin, kvalid,
                        hist=hist, hist_valid=hv)
    comp = lowered.compile()
    text = comp.as_text()

    ops = collections.Counter()
    for line in text.splitlines():
        m = re.search(r"=\s+\S+\s+(\w+)\(", line)
        if m:
            ops[m.group(1)] += 1

    L = config.num_layers
    total = sum(ops.values())
    print(f"=== optimised HLO, one decode step (S=1, {L} layers) ===")
    print(f"  total instructions      {total:6d}   ({total/L:.0f} per layer)")
    print(f"  fusion nodes            {ops['fusion']:6d}   "
          f"({ops['fusion']/L:.0f} per layer)")
    print(f"  dot / matmul            {ops['dot']:6d}")
    print()
    print("  top op kinds:")
    for k, v in ops.most_common(12):
        print(f"    {k:<24} {v:5d}")

    ca = comp.cost_analysis()
    ca = ca[0] if isinstance(ca, (list, tuple)) else ca
    flops = ca.get("flops")
    bytes_ = ca.get("bytes accessed")
    print()
    print("=== XLA cost analysis ===")
    if flops:
        print(f"  flops                   {flops/1e6:8.1f} MFLOP")
    if bytes_:
        print(f"  bytes accessed          {bytes_/1e6:8.1f} MB")
    print()
    print("=== 4090 estimate at batch 1 ===")
    if bytes_:
        print(f"  bandwidth (1008 GB/s)   {bytes_/1008e9*1000:8.3f} ms/token")
    print(f"  launch-bound floor      {ops['fusion']*4e-6*1000:8.3f} ms/token "
          f"(at 4 us/kernel, no CUDA graph)")

    # Dispatch floor: same call signature, no model. If this is also ~34 ms then
    # the decode step is not computing anything -- it is paying to move the
    # argument pytree and the KV cache across the jit boundary every step.
    import time

    @jax.jit
    def nul(params, tokens, kc, vc, pos, cos, sin, kvalid, hist, hv):
        return jnp.zeros((1, 1, 8192), jnp.float32), kc, vc

    args = (params, jnp.zeros((1, 1), jnp.int32), kc, vc,
            jnp.asarray(0, jnp.int32), cos, sin, kvalid, hist, hv)
    jax.block_until_ready(nul(*args))
    lat = []
    for _ in range(25):
        t0 = time.perf_counter()
        jax.block_until_ready(nul(*args))
        lat.append(time.perf_counter() - t0)
    print()
    print("=== dispatch floor (same args, no model) ===")
    print(f"  null call               {np.median(lat)*1000:8.2f} ms/token")
    n_leaves = len(jax.tree.leaves(params))
    print(f"  params pytree leaves    {n_leaves:6d}")
    print(f"  kv cache                {(kc.nbytes + vc.nbytes)/1e6:8.1f} MB "
          f"(returned fresh every step)")


if __name__ == "__main__":
    main()
