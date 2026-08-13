"""Needle 2 batched decode throughput on the 4090.

    ./needle2/extract/gpu.sh -m needle2.gpu.bench_batched [--arms reference,scan] \
        [--batches 1,8,32,64,128,256] [--max-len 320]

Measures issued tok/s: every stream runs the same number of steps at a fixed position, so
this is the throughput of the decode step itself, not of a generation policy. Useful
(post-EOS) tok/s needs real prompts and a stopping rule -- that is Stage 7, and the gap
between the two is why this file reports `issued` explicitly rather than `tok/s`.

Disciplines (both of these produced fictitious Needle 1 speedups when missing --
GPU_NOTES.md:119-135): shapes are fixed per row so nothing recompiles inside the timed
region, and every step blocks on the on-device argmax before the clock stops.
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "extract"))

import jax
import jax.numpy as jnp

import run_forward
from needle2.gpu.driver import Decoder
from needle2.gpu.model import forward_scan

ARMS = {"reference": None, "scan": forward_scan}
DTYPES = {"f32": jnp.float32, "bf16": jnp.bfloat16}
PROMPT = "What is the capital of France?"


def human(x):
    return f"{x:,.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="reference,scan")
    ap.add_argument("--batches", default="1,8,32,64,128,256")
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--gen-steps", type=int, default=32)
    ap.add_argument("--donate", action="store_true",
                    help="donate the KV cache buffers (in-place update)")
    ap.add_argument("--chunk", type=int, default=0,
                    help="fuse K decode steps per dispatch (0 = one per token)")
    # Weights and cache are separate flags because they are separate traffic: the
    # weights dominate at batch 1, the cache dominates at batch, and they cost very
    # different amounts of accuracy (see GPU_PORT_NOTES.md, Stage 4).
    ap.add_argument("--dtype", default="f32", choices=sorted(DTYPES))
    ap.add_argument("--kv-dtype", default=None, choices=sorted(DTYPES),
                    help="KV cache dtype; defaults to --dtype")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    batches = [int(x) for x in a.batches.split(",")]
    params, config, cfg, tok = run_forward.load_all()
    ids = tok.encode(run_forward.chat_prompt(PROMPT))
    kvd = a.kv_dtype or a.dtype
    print(f"backend {jax.default_backend()}  {jax.devices()}   "
          f"max_len={a.max_len}  prompt={len(ids)} tok  gen_steps={a.gen_steps}  "
          f"weights={a.dtype}  kv={kvd}\n")

    rows = []
    for arm in a.arms.split(","):
        dec = Decoder(params, config, max_len=a.max_len, pad_buckets=(128,),
                      forward=ARMS[arm], donate=a.donate, chunk=a.chunk,
                      dtype=DTYPES[a.dtype], kv_dtype=DTYPES[kvd])
        print(f"=== {arm}{'  (donated KV)' if a.donate else ''}"
              f"{f'  (chunk {a.chunk})' if a.chunk else ''}"
              f"  w={a.dtype} kv={kvd} ===")
        print(f"{'batch':>6s} {'step ms':>9s} {'p90 ms':>8s} {'issued tok/s':>13s} "
              f"{'per-stream':>11s} {'peak MB':>9s} {'compile s':>10s}")
        for b in batches:
            try:
                t0 = time.perf_counter()
                m = dec.time_batch(ids, b, gen_steps=a.gen_steps)
                m["wall_s"] = time.perf_counter() - t0
                m["arm"] = arm
                m["dtype"], m["kv_dtype"] = a.dtype, kvd
                rows.append(m)
                print(f"{b:>6d} {m['step_ms_median']:>9.2f} {m['step_ms_p90']:>8.2f} "
                      f"{human(m['agg_tok_s']):>13s} {m['per_stream_tok_s']:>11.1f} "
                      f"{m['peak_gpu_mb']:>9.0f} {m['wall_s']:>10.1f}")
            except Exception as e:
                msg = str(e).split("\n")[0][:90]
                print(f"{b:>6d} {'FAILED':>9s}  {msg}")
                rows.append({"arm": arm, "batch": b, "error": msg})
        print()

    best = {}
    for r in rows:
        if "agg_tok_s" in r:
            best[r["arm"]] = max(best.get(r["arm"], 0), r["agg_tok_s"])
    print("peak issued tok/s: " + "  ".join(f"{k} {human(v)}" for k, v in best.items()))
    print("reference points:  needle1 B=256 21,635   needle2 cpu binary 540   "
          "needle2 gpu ref B=1 136")

    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=1))
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
