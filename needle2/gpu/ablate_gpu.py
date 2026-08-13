"""Batch-1 cost attribution for the scan arm, on the GPU backend.

The Stage-1 ablation table in the report was taken on the *CPU* backend, where XLA
fuses and schedules completely differently (459,560 HLO instructions vs 53,631 on
GPU for the same model). "Sinkhorn is 0.4%" is a CPU claim and does not transfer.

This measures, at batch 1, how much of the step each component actually costs on the
GPU by removing it and re-timing. Ablations change numerics -- they are timing probes,
not candidate implementations. Each replacement stays data-dependent so XLA cannot
constant-fold the consumer chain away and flatter the result.

The Sinkhorn iteration sweep is the load-bearing measurement: cost should be linear in
`iters`, and the slope x 20 is the true total Sinkhorn cost, independent of whatever
fixed overhead the surrounding code has.

Usage: ./needle2/extract/gpu.sh -m needle2.gpu.ablate_gpu [--batch N] [--steps N]
"""
import argparse
import functools
import json
import pathlib
import sys

# Must precede any `needle.*` import: the repo root holds Needle *1*'s `needle/`
# package, which shadows the v2 reference until `v2ref` prepends the worktree.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "extract"))
import run_forward as rf

import jax
import jax.numpy as jnp

from needle2.gpu import driver as drv
from needle2.gpu import model as gm
from needle2.gpu import probe_b1 as probe
from needle.model import decode as nd

PROMPT = "What is the weather in Tokyo and what time is it there right now?"


# ---------------------------------------------------------------- sinkhorn variants

def sinkhorn_iters(logits, iters):
    """The reference algorithm with a settable iteration count."""
    log_K = logits
    for _ in range(iters):
        log_K = log_K - jax.nn.logsumexp(log_K, axis=-1, keepdims=True)
        log_K = log_K - jax.nn.logsumexp(log_K, axis=-2, keepdims=True)
    return jnp.exp(log_K)


def sinkhorn_linear(logits, iters=20):
    """Same fixed point, computed in the linear domain.

    exp() once up front, then alternating divide-by-sum. Trades the numerical headroom
    of the log domain for cheaper per-iteration ops (sum vs logsumexp, which is
    max/sub/exp/sum/log). Inputs here are a_res*res + b_res with a_res ~ 0.01 and b_res
    initialised to 4*I, so the dynamic range is small and overflow is not a live risk --
    but this is still a timing probe, and parity has to be re-gated before it ships.
    """
    K = jnp.exp(logits)
    for _ in range(iters):
        K = K / jnp.sum(K, axis=-1, keepdims=True)
        K = K / jnp.sum(K, axis=-2, keepdims=True)
    return K


def sinkhorn_unrolled(logits, iters=20):
    """Log-domain, but with the length-4 reductions written out as elementwise ops.

    logsumexp over a 4-vector is a *reduce* in HLO, which forces a fusion boundary.
    Spelling the same arithmetic as explicit slices keeps every op elementwise, so XLA
    should be free to fuse the whole 20-iteration chain. If this is much faster than the
    reference form, the cost was reduction boundaries, not arithmetic.
    """
    def lse(t, axis):
        parts = [jax.lax.index_in_dim(t, j, axis, keepdims=True) for j in range(4)]
        m = functools.reduce(jnp.maximum, parts)
        s = sum(jnp.exp(p - m) for p in parts)
        return m + jnp.log(s)

    log_K = logits
    for _ in range(iters):
        log_K = log_K - lse(log_K, -1)
        log_K = log_K - lse(log_K, -2)
    return log_K if False else jnp.exp(log_K)


# ---------------------------------------------------------------- other components

def _no_hadamard(x, d1, d2, d3, n):
    return x * 1e-6


def _no_attn(x, lp, kc, vc, i, pos, cos_s, sin_s, cfg, key_valid):
    return x * 1e-6, kc, vc


def _no_engram_kv(params, cfg, hist, hist_valid, pos, S):
    sites = len(cfg.engram_layers)
    B = hist.shape[0]
    z = jnp.zeros((sites, B, S, cfg.d_model), jnp.float32)
    return z, z


ARMS = {
    "base":        lambda: None,
    "sink16":      lambda: _patch_sink(16),
    "sink12":      lambda: _patch_sink(12),
    "sink8":       lambda: _patch_sink(8),
    "sink4":       lambda: _patch_sink(4),
    "sink1":       lambda: _patch_sink(1),
    "sink0":       lambda: _patch_sink(0),
    "sink_linear": lambda: setattr(gm, "_sinkhorn", sinkhorn_linear),
    "sink_unroll": lambda: setattr(gm, "_sinkhorn", sinkhorn_unrolled),
    "no_hadamard": lambda: setattr(nd, "_hadamard", _no_hadamard),
    "no_attn":     lambda: setattr(gm, "_attn_5d", _no_attn),
    "no_engram":   lambda: setattr(nd, "_engram_kv", _no_engram_kv),
}

_ORIG = {}


def _patch_sink(n):
    setattr(gm, "_sinkhorn", functools.partial(sinkhorn_iters, iters=n))


def _save():
    _ORIG["gm_sinkhorn"] = gm._sinkhorn
    _ORIG["gm_attn"] = gm._attn_5d
    _ORIG["nd_hadamard"] = nd._hadamard
    _ORIG["nd_engram_kv"] = nd._engram_kv


def _restore():
    gm._sinkhorn = _ORIG["gm_sinkhorn"]
    gm._attn_5d = _ORIG["gm_attn"]
    nd._hadamard = _ORIG["nd_hadamard"]
    nd._engram_kv = _ORIG["nd_engram_kv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--repeat", type=int, default=1,
                    help="re-time each arm N times; spread across repeats is the noise floor")
    ap.add_argument("--donate", action="store_true")
    ap.add_argument("--fused", type=int, default=0,
                    help="time via a K-step fused loop (GPU-bound); 0 = per-step driver")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    params, config, _cfg, tok = rf.load_all()
    enc = tok.encode(PROMPT)
    ids = enc.ids if hasattr(enc, "ids") else enc

    _save()
    print(f"backend={jax.devices()[0].platform} batch={a.batch} "
          f"max_len={a.max_len} steps={a.steps}\n")
    print(f"{'arm':<14}{'ms/step':>10}{'tok/s':>10}{'delta ms':>11}{'share':>9}")
    print("-" * 54)

    rows, base_ms = [], None
    for name in a.arms.split(","):
        name = name.strip()
        if name not in ARMS:
            print(f"  ?? unknown arm {name}", file=sys.stderr)
            continue
        _restore()
        ARMS[name]()
        d = drv.Decoder(params, config, max_len=a.max_len,
                        pad_buckets=(256,), forward=gm.forward_scan)
        try:
            if a.fused:
                # The per-step driver is host-bound (4.9 ms wall over ~2.4 ms of GPU),
                # so removing GPU work does not show up there at all -- which is exactly
                # why the first run of this table read as "nothing costs anything". The
                # fused multi-step loop is GPU-bound, so ablations are visible.
                ms = probe.arm_fused(d, ids, a.steps, 4, a.fused)
            elif a.batch == 1:
                ms = d.time_steps(ids, steps=a.steps)["step_ms_median"]
            else:
                m = d.time_batch(ids, a.batch, gen_steps=a.steps)
                ms = m["step_ms_median"]
        except Exception as e:
            print(f"{name:<14}  FAILED  {type(e).__name__}: {str(e)[:60]}")
            continue
        if name == "base":
            base_ms = ms
        dlt = (base_ms - ms) if base_ms is not None else float("nan")
        share = 100.0 * dlt / base_ms if base_ms else float("nan")
        tps = a.batch * 1000.0 / ms
        print(f"{name:<14}{ms:>10.3f}{tps:>10.1f}{dlt:>11.3f}{share:>8.1f}%")
        rows.append(dict(arm=name, ms=ms, tok_s=tps, delta_ms=dlt, share_pct=share))
        del d

    _restore()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
