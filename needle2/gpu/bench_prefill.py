"""Prefill throughput: how fast can we ingest a prompt?

Decode is depth-bound and launch-bound; prefill is neither. It processes S tokens in
one pass, so it is the arm where the 4090 should actually look like a 4090, and it is
measured separately because a decode-shaped optimisation tells you nothing about it.

Two things this is built to expose:

1. **Padding waste.** `Decoder` right-pads the prompt to a bucket so the graph compiles
   once. A 27-token prompt padded to 256 does 9.5x the necessary work, and the *useful*
   tok/s (real tokens / wall) is what a caller feels. Both are reported; the gap is the
   cost of the bucket.
2. **Matmul precision.** JAX's f32 default does not use the tensor cores. `--precision`
   sweeps that, since prefill is the arm where FLOP rate can bind.

    ./needle2/extract/gpu.sh -m needle2.gpu.bench_prefill [--buckets 32,64,128,256,512]
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "extract"))

import jax
import jax.numpy as jnp
import numpy as np

import run_forward
from needle2.gpu.driver import Decoder, peak_gpu_mb
from needle2.gpu.model import forward_scan

# 43.63M params, 2 FLOP per param per token, plus attention -- close enough for a
# utilisation number, and it is the same denominator across rows.
PARAMS = 43_630_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", default="32,64,128,256,512")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--precision", default="default",
                    help="default | tensorfloat32 | highest (jax_default_matmul_precision)")
    ap.add_argument("--dtype", default="f32", choices=("f32", "bf16"))
    ap.add_argument("--kv-dtype", default=None, choices=("f32", "bf16"))
    ap.add_argument("--real-tokens", type=int, default=0,
                    help="if set, pad this many real tokens up to each bucket and also "
                         "report useful tok/s")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.precision != "default":
        jax.config.update("jax_default_matmul_precision", a.precision)

    buckets = [int(x) for x in a.buckets.split(",")]
    params, config, cfg, tok = run_forward.load_all()
    base_ids = tok.encode(run_forward.chat_prompt("What is the capital of France?"))

    dts = {"f32": jnp.float32, "bf16": jnp.bfloat16}
    kvd = a.kv_dtype or a.dtype
    print(f"backend {jax.default_backend()}  max_len={a.max_len}  "
          f"precision={a.precision}  weights={a.dtype}  kv={kvd}\n")
    print(f"{'S':>6} {'ms':>9} {'tok/s':>10} {'GFLOP':>8} {'TFLOP/s':>9} "
          f"{'peak MB':>9} {'compile s':>10}")
    rows = []
    for S in buckets:
        if S >= a.max_len:
            continue
        ids = (base_ids * (S // len(base_ids) + 1))[:S]
        dec = Decoder(params, config, max_len=a.max_len, pad_buckets=(S,),
                      forward=forward_scan, dtype=dts[a.dtype], kv_dtype=dts[kvd])
        t0 = time.perf_counter()
        out = dec._prefill(ids)
        jax.block_until_ready(out[0])
        compile_s = time.perf_counter() - t0

        lat = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            out = dec._prefill(ids)
            jax.block_until_ready(out[0])
            lat.append(time.perf_counter() - t0)
        ms = float(np.median(lat)) * 1000
        gflop = 2 * PARAMS * S / 1e9
        print(f"{S:>6} {ms:>9.2f} {S / (ms / 1000):>10,.0f} {gflop:>8.1f} "
              f"{gflop / ms:>9.2f} {peak_gpu_mb():>9.0f} {compile_s:>10.1f}")
        rows.append(dict(S=S, ms=ms, tok_s=S / (ms / 1000), gflop=gflop,
                         tflop_s=gflop / ms, precision=a.precision,
                         dtype=a.dtype, kv_dtype=kvd))
        del dec

    if a.real_tokens:
        n = a.real_tokens
        print(f"\nuseful tok/s for a {n}-token prompt padded to each bucket:")
        for r in rows:
            if r["S"] >= n:
                print(f"  bucket {r['S']:>4}: {n / (r['ms'] / 1000):>9,.0f} useful "
                      f"tok/s  ({r['S'] / n:.1f}x padding waste)")

    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
