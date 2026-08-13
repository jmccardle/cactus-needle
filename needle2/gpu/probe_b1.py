"""Where does the batch-1 step actually go?

`ablate_gpu.py` showed that removing *any* model component -- all 27 attention blocks,
the whole Sinkhorn, the Hadamard MLP -- moves the batch-1 step by less than the noise
floor. So the 4.3 ms is not the model. This isolates the dispatch path instead.

Arms, each a real candidate fix rather than only a probe:

  host_arrays  the current `time_steps` pattern: `jnp.asarray(hist/hv/kvalid)` rebuilt
               from numpy every step, so three host->device transfers per token.
  device_res   the same three arrays created once on device and updated with `.at[].set`,
               so no transfer -- isolates the cost of those copies.
  frozen       no per-step bookkeeping update at all. Numerically wrong after the first
               step (history stops advancing) but it is the floor: one dispatch, one
               execution, nothing else.
  fused_k      K decode steps fused into one jitted `lax.scan`, so the host dispatches
               once per K tokens instead of once per token. If per-token time collapses
               here, the bottleneck is host round-trip, not the GPU.

Read the arms as a subtraction: host_arrays - device_res is transfer cost, device_res -
frozen is bookkeeping, and frozen - fused_k is per-step host round-trip.

Usage: ./needle2/extract/gpu.sh -m needle2.gpu.probe_b1 [--fused-k 16] [--donate]
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "extract"))
import run_forward as rf

import numpy as np
import jax
import jax.numpy as jnp

from needle2.gpu import driver as drv
from needle2.gpu import model as gm

PROMPT = "What is the weather in Tokyo and what time is it there right now?"
FEED = 24          # constant fed token, so we time the step and not what the model says


def _prep(d, ids):
    n = len(ids)
    pad_to = drv._next_bucket(n, d.pad_buckets)
    kc, vc = d._empty_cache()
    hist = np.zeros((1, d.max_len), np.int32)
    hv = np.zeros((1, d.max_len), bool)
    kvalid = np.zeros((1, d.max_len), bool)
    hist[0, :n] = ids
    hv[0, :n] = True
    kvalid[0, :n] = True
    padded = ids + [0] * (pad_to - n)
    out = d.fwd(d.params, d.dcfg, jnp.asarray([padded], jnp.int32), kc, vc,
                jnp.asarray(0, jnp.int32), d.cos, d.sin, jnp.asarray(kvalid),
                hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
    jax.block_until_ready(out)
    _, kc, vc = out
    return n, kc, vc, hist, hv, kvalid


def _median_ms(lat, warm):
    return float(np.median(lat[warm:])) * 1000


def arm_host_arrays(d, ids, steps, warm):
    n, kc, vc, hist, hv, kvalid = _prep(d, ids)
    lat, pos = [], n
    for _ in range(warm + steps):
        hist[0, pos] = FEED
        hv[0, pos] = True
        kvalid[0, pos] = True
        t0 = time.perf_counter()
        logits, kc, vc = d.fwd(
            d.params, d.dcfg, jnp.asarray([[FEED]], jnp.int32), kc, vc,
            jnp.asarray(pos, jnp.int32), d.cos, d.sin, jnp.asarray(kvalid),
            hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
        logits.block_until_ready()
        lat.append(time.perf_counter() - t0)
        pos = pos + 1 if pos < d.max_len - 2 else n
    return _median_ms(lat, warm)


def arm_device_res(d, ids, steps, warm, frozen=False):
    n, kc, vc, hist, hv, kvalid = _prep(d, ids)
    dh, dv, dk = jnp.asarray(hist), jnp.asarray(hv), jnp.asarray(kvalid)
    tok = jnp.asarray([[FEED]], jnp.int32)
    one_t = jnp.ones((1, 1), bool)
    tok_t = jnp.asarray([[FEED]], jnp.int32)

    @jax.jit
    def bookkeep(dh, dv, dk, pos):
        z = jnp.asarray(0, jnp.int32)
        return (jax.lax.dynamic_update_slice(dh, tok_t, (z, pos)),
                jax.lax.dynamic_update_slice(dv, one_t, (z, pos)),
                jax.lax.dynamic_update_slice(dk, one_t, (z, pos)))

    lat, pos = [], n
    for _ in range(warm + steps):
        t0 = time.perf_counter()
        p = jnp.asarray(pos, jnp.int32)
        if not frozen:
            dh, dv, dk = bookkeep(dh, dv, dk, p)
        logits, kc, vc = d.fwd(d.params, d.dcfg, tok, kc, vc, p, d.cos, d.sin, dk,
                               hist=dh, hist_valid=dv)
        logits.block_until_ready()
        lat.append(time.perf_counter() - t0)
        pos = pos + 1 if pos < d.max_len - 2 else n
    return _median_ms(lat, warm)


def arm_fused(d, ids, steps, warm, k):
    """K decode steps inside one jit. Host dispatches once per K tokens."""
    n, kc, vc, hist, hv, kvalid = _prep(d, ids)

    def multi(params, kc, vc, tok, pos, cos, sin, dk, dh, dv):
        z = jnp.asarray(0, jnp.int32)
        one_t = jnp.ones((1, 1), bool)

        def body(carry, _):
            tok, kc, vc, pos, dk, dh, dv = carry
            dh = jax.lax.dynamic_update_slice(dh, tok, (z, pos))
            dv = jax.lax.dynamic_update_slice(dv, one_t, (z, pos))
            dk = jax.lax.dynamic_update_slice(dk, one_t, (z, pos))
            logits, kc, vc = gm.forward_scan(params, d.dcfg, tok, kc, vc, pos, cos, sin,
                                             key_valid=dk, hist=dh, hist_valid=dv)
            nxt = jnp.argmax(logits[:, -1], axis=-1).astype(jnp.int32)[:, None]
            return (nxt, kc, vc, pos + 1, dk, dh, dv), nxt[:, 0]

        carry, out = jax.lax.scan(body, (tok, kc, vc, pos, dk, dh, dv), None, length=k)
        return out, carry[1], carry[2]

    fused = jax.jit(multi, donate_argnums=(1, 2) if d.donate else ())
    dh, dv, dk = jnp.asarray(hist), jnp.asarray(hv), jnp.asarray(kvalid)
    tok = jnp.asarray([[FEED]], jnp.int32)

    lat = []
    reps = max(3, (warm + steps) // k + 1)
    for r in range(reps):
        t0 = time.perf_counter()
        out, kc2, vc2 = fused(d.params, kc, vc, tok, jnp.asarray(n, jnp.int32),
                              d.cos, d.sin, dk, dh, dv)
        jax.block_until_ready(out)
        lat.append((time.perf_counter() - t0) / k)
        if not d.donate:           # donated buffers are invalid after the call
            kc, vc = kc2, vc2
        else:
            kc, vc = d._empty_cache()
    return _median_ms(lat, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--fused-k", type=int, default=16)
    ap.add_argument("--donate", action="store_true")
    ap.add_argument("--arms", default="host_arrays,device_res,frozen,fused")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    params, config, _cfg, tok = rf.load_all()
    enc = tok.encode(PROMPT)
    ids = enc.ids if hasattr(enc, "ids") else enc

    d = drv.Decoder(params, config, max_len=a.max_len, pad_buckets=(256,),
                    forward=gm.forward_scan, donate=a.donate)

    fns = {
        "host_arrays": lambda: arm_host_arrays(d, ids, a.steps, a.warm),
        "device_res":  lambda: arm_device_res(d, ids, a.steps, a.warm),
        "frozen":      lambda: arm_device_res(d, ids, a.steps, a.warm, frozen=True),
        "fused":       lambda: arm_fused(d, ids, a.steps, a.warm, a.fused_k),
    }

    tag = f" [{a.tag}]" if a.tag else ""
    print(f"backend={jax.devices()[0].platform} max_len={a.max_len} "
          f"donate={a.donate} fused_k={a.fused_k}{tag}\n")
    print(f"{'arm':<14}{'ms/token':>11}{'tok/s':>10}")
    print("-" * 35)
    rows = []
    for name in a.arms.split(","):
        name = name.strip()
        if name not in fns:
            continue
        try:
            ms = fns[name]()
        except Exception as e:
            print(f"{name:<14}  FAILED  {type(e).__name__}: {str(e)[:70]}")
            continue
        print(f"{name:<14}{ms:>11.3f}{1000.0 / ms:>10.1f}")
        rows.append(dict(arm=name, tag=a.tag, ms=ms, tok_s=1000.0 / ms))

    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
