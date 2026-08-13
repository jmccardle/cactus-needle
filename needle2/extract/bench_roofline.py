"""Is the JAX CPU decode step compute-bound or weight-bandwidth-bound?

bench_ablate.py showed that removing HadamardMLP entirely, removing Sinkhorn
entirely, and removing the engram branch each move the 34.6 ms/token decode step
by under 1%. So the cost is not in any of the architectural pieces -- which means
it is in the one thing every one of them shares: reading 43.6 M f32 parameters
out of DRAM once per token, at batch 1, with nothing to amortise them against.

This measures the floor directly. `sweep` does the least work you can do while
still touching every weight byte (one reduction per leaf, summed). If the decode
step lands near that floor, the model is bandwidth-bound and no amount of kernel
work on the *ops* will help -- only shrinking the *bytes* will.

Reported separately: params actually read per decode token. The two engram
tables (4 x 8192 x 128 each) are gathered, not streamed, so only 4 rows of 128
are touched per site per token; they are excluded from the per-token figure.
"""
import time

import numpy as np

import run_forward

import jax
import jax.numpy as jnp

REPS = 20


def leaf_bytes(tree):
    return sum(int(np.prod(x.shape)) * x.dtype.itemsize
               for x in jax.tree.leaves(tree))


def main():
    params, config, cfg, tok = run_forward.load_all()
    params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params)

    total = leaf_bytes(params)
    eng = sum(leaf_bytes(params[k]) for k in params if k.startswith("engrams_"))
    tables = sum(int(np.prod(params[k]["embedding"].shape)) * 4
                 for k in params if k.startswith("engrams_"))
    streamed = total - tables

    @jax.jit
    def sweep(p):
        return sum(jnp.sum(x) for x in jax.tree.leaves(p))

    sweep(params).block_until_ready()
    lat = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        sweep(params).block_until_ready()
        lat.append(time.perf_counter() - t0)
    t_sweep = float(np.median(lat))

    n = 1 << 26                                   # 256 MB f32, well past L3
    a = jnp.arange(n, dtype=jnp.float32)
    red = jax.jit(jnp.sum)
    red(a).block_until_ready()
    lat = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        red(a).block_until_ready()
        lat.append(time.perf_counter() - t0)
    t_stream = float(np.median(lat))

    print("=== parameter footprint (f32) ===")
    print(f"  all params                {total/1e6:8.1f} MB")
    print(f"  engram modules            {eng/1e6:8.1f} MB "
          f"(of which {tables/1e6:.1f} MB is gathered, not streamed)")
    print(f"  streamed per decode token {streamed/1e6:8.1f} MB")
    print()
    print("=== achievable read bandwidth on this box ===")
    print(f"  flat 256 MB reduction     {t_stream*1000:8.2f} ms  -> "
          f"{n*4/t_stream/1e9:6.2f} GB/s")
    print(f"  full param sweep          {t_sweep*1000:8.2f} ms  -> "
          f"{total/t_sweep/1e9:6.2f} GB/s")
    print()
    print("=== roofline for one decode token ===")
    bw = total / t_sweep
    print(f"  bandwidth floor           {streamed/bw*1000:8.2f} ms/token "
          f"-> {bw/streamed:6.1f} tok/s")
    print(f"  measured (bench_ablate)      34.62 ms/token ->    28.9 tok/s")
    print()
    print("=== what the shipped binary streams instead ===")
    print(f"  2-bit packed weights          13.7 MB  ({streamed/13.7e6:.1f}x less)")
    print(f"  at the same {bw/1e9:.2f} GB/s          "
          f"{13.7e6/bw*1000:8.2f} ms/token -> {bw/13.7e6:6.1f} tok/s")
    print(f"  binary, measured               1.85 ms/token ->   540.0 tok/s")


if __name__ == "__main__":
    main()
