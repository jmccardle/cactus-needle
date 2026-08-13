"""End-to-end serving numbers for Needle 2: TTFT, prefill, and decode, one consistent run.

    ./needle2/extract/gpu.sh -m needle2.gpu.bench_serving [--batches 1,8,32,64,128,256]
        [--kv-dtype bf16] [--max-new 96] [--chunk 16]

Why this exists rather than reading them off `bench_batched` and `bench_prefill`: those
two answer different questions under different settings (`max_len`, autotune, pad bucket,
prompt), and the numbers scattered through `GPU_PORT_NOTES.md` are not mutually
comparable. Everything here comes from one process, one prompt, one `max_len`, one
dtype configuration -- so the columns can be read across.

What is measured, and what each one is not:

  **TTFT** -- wall clock from "we have token IDs" to "the first generated ID is on the
  host". Includes the host-side bookkeeping arrays, the prefill dispatch, and the
  blocking argmax read, because a caller waiting for a first token waits for all three.
  Excludes compilation, which is reported separately as a cold cost: it is once per
  process, not once per request.

  **Prefill tok/s** -- prompt tokens per second during that same prefill. Reported two
  ways, because the difference is pure padding waste: `padded` counts the bucket the
  prompt was rounded up to (what the GPU actually processed), `useful` counts the real
  prompt (what the user asked for). `GPU_PORT_NOTES.md` records a 1.46x gap on a short
  prompt from this alone.

  **Decode per-stream vs aggregate** -- per-stream is 1/step, i.e. what one user's
  tokens-per-second feels like. Aggregate is `batch/step`, i.e. what the box serves.
  Batching trades the first for the second and the two must be quoted together;
  aggregate alone flatters, per-stream alone hides the whole point of batching.

  **e2e** -- prefill plus every decode step for `max_new` tokens, which is the only
  number a request actually experiences. It is always below the decode figure because
  TTFT is amortised over `max_new` tokens, not zero.

All decode figures are *issued*, not useful: every stream runs every step because the
driver's scan has a fixed length. EOS-aware early exit is Stage 7; until then the useful
number is lower by whatever fraction of streams finished early, and this file cannot see
that.

`max_len` defaults to `pad_bucket + max_new` rather than a round number. That is not
tidiness -- the decode step is linear in `max_len` at ~0.027 ms per cache slot at B=256
(GPU_PORT_NOTES.md, Stage 6 recon), so an oversized cache is the single largest cost in
a batched step. Sizing it to the workload is free and is worth ~2x.
"""
import argparse
import contextlib
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "extract"))

import jax
import jax.numpy as jnp

import run_forward
from needle2.gpu.driver import Decoder, _CompileGuard, peak_gpu_mb
from needle2.gpu.model import forward_scan

DTYPES = {"f32": jnp.float32, "bf16": jnp.bfloat16}
PROMPT = "What is the weather in Tokyo and what time is it there right now?"


def _bucket(n, step=32):
    return max(step, ((n + step - 1) // step) * step)


def _ttft(d, ids, batch):
    """One prefill, blocking on the first generated ID reaching the host."""
    t0 = time.perf_counter()
    logits, kc, vc, hist, hv, kvalid = d._prefill(ids, batch=batch)
    first = int(jnp.argmax(logits[0, len(ids) - 1]))     # NOT [-1]: pads follow
    ttft = time.perf_counter() - t0
    return ttft, first, (logits, kc, vc, hist, hv, kvalid)


def _decode_ms(d, ids, batch, state, steps, warm):
    """Median per-token ms over fused blocks, timed whole and divided by the block."""
    n = len(ids)
    _, kc, vc, hist, hv, kvalid = state
    dh, dv, dk = jnp.asarray(hist), jnp.asarray(hv), jnp.asarray(kvalid)
    tok = jnp.full((batch, 1), 24, jnp.int32)
    pos = jnp.asarray(n, jnp.int32)
    k = d.chunk or 1
    lat = []
    with contextlib.ExitStack() as stack:
        guard = _CompileGuard(stack, warm)
        for i in range(warm + max(1, steps // k)):
            guard.tick(i)
            t0 = time.perf_counter()
            if d.chunk:
                blk, tok, kc, vc, pos, dk, dh, dv = d._fused(k)(
                    d.params, kc, vc, tok, pos, d.cos, d.sin, dk, dh, dv)
                jax.block_until_ready(blk)
            else:
                logits, kc, vc = d.fwd(d.params, d.dcfg, tok, kc, vc, pos,
                                       d.cos, d.sin, dk, hist=dh, hist_valid=dv)
                tok = jnp.argmax(logits[:, -1], axis=-1)[:, None].astype(jnp.int32)
                tok.block_until_ready()
                pos = pos + 1
            lat.append((time.perf_counter() - t0) / k)
            # Wrap rather than run off the end of the cache; the shapes are identical
            # either way, so this changes nothing that is being timed.
            if int(pos) >= d.max_len - k - 1:
                pos = jnp.asarray(n, jnp.int32)
    guard.check(f"bench_serving decode B={batch}")
    return float(np.median(lat[warm:])) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,8,32,64,128,256")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--dtype", default="f32", choices=sorted(DTYPES))
    ap.add_argument("--kv-dtype", default=None, choices=sorted(DTYPES))
    ap.add_argument("--max-len", type=int, default=0, help="0 = pad bucket + max_new")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    params, config, _cfg, tok = run_forward.load_all()
    enc = tok.encode(run_forward.chat_prompt(PROMPT))
    ids = list(enc.ids if hasattr(enc, "ids") else enc)
    n = len(ids)
    pad = _bucket(n)
    max_len = a.max_len or (pad + a.max_new)

    print(f"backend={jax.devices()[0].platform}  weights={a.dtype}  "
          f"kv={a.kv_dtype or a.dtype}  chunk={a.chunk}")
    print(f"prompt={n} tok (padded to {pad})  max_new={a.max_new}  max_len={max_len}\n")
    print(f"{'batch':>6}{'compile s':>11}{'TTFT ms':>10}{'prefill/s':>11}"
          f"{'useful/s':>10}{'step ms':>9}{'per-stream':>12}{'aggregate':>11}"
          f"{'e2e agg':>10}{'peak MB':>9}")
    print("-" * 99)

    rows = []
    for batch in [int(x) for x in a.batches.split(",")]:
        d = Decoder(params, config, max_len=max_len, pad_buckets=(pad,),
                    forward=forward_scan, donate=True, chunk=a.chunk,
                    dtype=DTYPES[a.dtype],
                    kv_dtype=DTYPES[a.kv_dtype] if a.kv_dtype else None)
        try:
            t0 = time.perf_counter()
            _, first, state = _ttft(d, ids, batch)          # cold: includes compile
            compile_s = time.perf_counter() - t0
            ttft, first, state = _ttft(d, ids, batch)       # warm: the real TTFT
            step_ms = _decode_ms(d, ids, batch, state, a.steps, a.warm)
        except Exception as e:
            print(f"{batch:>6}   FAILED  {type(e).__name__}: {str(e)[:60]}")
            continue

        per_stream = 1000.0 / step_ms
        agg = batch * per_stream
        e2e_s = ttft + (a.max_new - 1) * step_ms / 1000.0
        row = {
            "batch": batch, "compile_s": compile_s, "ttft_ms": ttft * 1000,
            "prefill_tok_s": batch * pad / ttft, "useful_prefill_tok_s": batch * n / ttft,
            "step_ms": step_ms, "per_stream_tok_s": per_stream, "agg_tok_s": agg,
            "e2e_agg_tok_s": batch * a.max_new / e2e_s, "peak_mb": peak_gpu_mb(),
            "first_token": first, "weights": a.dtype, "kv": a.kv_dtype or a.dtype,
            "max_len": max_len, "pad": pad, "prompt_tokens": n,
        }
        rows.append(row)
        print(f"{batch:>6}{compile_s:>11.1f}{row['ttft_ms']:>10.1f}"
              f"{row['prefill_tok_s']:>11,.0f}{row['useful_prefill_tok_s']:>10,.0f}"
              f"{step_ms:>9.2f}{per_stream:>12,.0f}{agg:>11,.0f}"
              f"{row['e2e_agg_tok_s']:>10,.0f}{row['peak_mb']:>9,.0f}")

    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
