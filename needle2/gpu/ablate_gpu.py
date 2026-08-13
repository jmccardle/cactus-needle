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
import math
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


# ---------------------------------------------------------------- hadamard variants

def _fwht(z):
    """Sylvester-ordered fast Walsh-Hadamard transform, normalised by 1/sqrt(n).

    log2(512) = 9 stages, each a reshape/slice/stack that XLA cannot keep in registers
    across the stage boundary -- so nine full HBM round-trips of the (B,S,512) activation
    where the dense form does one GEMM. That asymmetry is the whole point of the arm.
    """
    n = z.shape[-1]
    lead = z.shape[:-1]
    h = 1
    while h < n:
        y = z.reshape(*lead, n // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        z = jnp.stack([a + b, a - b], axis=-2).reshape(*lead, n)
        h *= 2
    return z * (1.0 / math.sqrt(n))


def _hadamard_fwht(z, d1, d2, d3, d_model):
    """`decode._hadamard` with the two dense 512x512 Walsh matmuls as butterflies.

    The plan's Stage 6 item 1 names this as the *null hypothesis* for a fused Pallas
    Hadamard kernel: the FLOP saving is real (2 x 512^2 MAC/layer, ~29% of the block's
    matmul work) but at batch those GEMMs are cheap tensor-core work, and a naive JAX
    butterfly pays for the saving in traffic and launches. Unlike the other arms here
    this one is numerically equivalent -- `check_fwht` asserts it against the dense Walsh
    matrix -- so it is a candidate implementation being priced, not a timing probe.
    """
    n = 1 << (d_model - 1).bit_length()
    pad = n - d_model
    if pad:
        z = jnp.pad(z, ((0, 0), (0, 0), (0, pad)))
    z = _fwht(d1 * z)
    z = _fwht(jax.nn.silu(d2 * z))
    return (d3 * z)[..., :d_model]


def check_fwht():
    """Ordering check: a butterfly that does not match `_walsh_matrix` is a wrong model.

    The reference product is taken in **numpy float64**, not as a JAX f32 matmul on the
    GPU. Done the obvious way this check fails at 2.5e-04 -- which is the reference's own
    reduced-precision matmul error over a 512-term reduction, not a mis-ordered
    butterfly. A real ordering mismatch permutes the output and shows up at O(1), so the
    threshold below is comfortably able to tell the two apart.
    """
    import numpy as np
    from needle.model.architecture import _walsh_matrix
    x = np.random.default_rng(0).standard_normal((2, 3, 512))
    ref = x @ np.asarray(_walsh_matrix(512), np.float64)
    got = np.asarray(_fwht(jnp.asarray(x, jnp.float32)), np.float64)
    err = float(np.max(np.abs(ref - got)) / np.max(np.abs(ref)))
    assert err < 1e-5, f"butterfly ordering does not match _walsh_matrix ({err:.2e})"
    return err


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


# `model.py` calls `_sinkhorn_unrolled`, so that is the symbol to patch. Patching
# `_sinkhorn` (which is only re-exported for this harness) would ablate nothing and
# read as "Sinkhorn is free" -- the same class of silent no-op that made the first
# run of this table meaningless.
ARMS = {
    "base":        lambda: None,
    "sink16":      lambda: _patch_sink(16),
    "sink12":      lambda: _patch_sink(12),
    "sink8":       lambda: _patch_sink(8),
    "sink4":       lambda: _patch_sink(4),
    "sink1":       lambda: _patch_sink(1),
    "sink0":       lambda: _patch_sink(0),
    "sink_ref":    lambda: _set(sinkhorn_iters_ref),
    "sink_linear": lambda: _set(sinkhorn_linear),
    "no_hadamard": lambda: setattr(nd, "_hadamard", _no_hadamard),
    "fwht":        lambda: setattr(nd, "_hadamard", _hadamard_fwht),
    "no_attn":     lambda: setattr(gm, "_attn_5d", _no_attn),
    "no_engram":   lambda: setattr(nd, "_engram_kv", _no_engram_kv),
}

_ORIG = {}
_LIVE = "_sinkhorn_unrolled"


def _set(fn):
    setattr(gm, _LIVE, fn)


def _patch_sink(n):
    """The *shipped* function at `n` iterations, so the slope is the real current cost.

    Taken from `_ORIG` rather than re-typed here: a local copy would silently stop
    tracking `model.py` the moment either changed.
    """
    _set(functools.partial(_ORIG["gm_sink"], iters=n))


def sinkhorn_iters_ref(logits, iters=20):
    """The pre-optimisation `logsumexp` form -- shows what the unroll bought."""
    return sinkhorn_iters(logits, iters)


def _save():
    _ORIG["gm_sink"] = getattr(gm, _LIVE)
    _ORIG["gm_attn"] = gm._attn_5d
    _ORIG["nd_hadamard"] = nd._hadamard
    _ORIG["nd_engram_kv"] = nd._engram_kv


def _restore():
    setattr(gm, _LIVE, _ORIG["gm_sink"])
    gm._attn_5d = _ORIG["gm_attn"]
    nd._hadamard = _ORIG["nd_hadamard"]
    nd._engram_kv = _ORIG["nd_engram_kv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=320)
    # The prefill score tensor is (B,KV,reps,pad,max_len). At B=256 a 256-token bucket
    # asks for gigabytes and OOMs before a single decode step runs, so batched rows want
    # a bucket that matches the prompt. Must not exceed --max-len.
    ap.add_argument("--pad", type=int, default=256)
    # At batch, `--fused` does not apply (probe.arm_fused is a batch-1 path), so the
    # decode loop must be made GPU-bound the way the serving path does it: `chunk` K
    # steps per dispatch. Without this a batched row measures host dispatch and every
    # arm reads the same -- the exact failure mode this file's docstring warns about.
    ap.add_argument("--chunk", type=int, default=0)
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
          f"max_len={a.max_len} steps={a.steps}")
    if "fwht" in a.arms:
        print(f"fwht vs dense Walsh: max rel err {check_fwht():.2e} (equivalent)")
    print()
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
                        pad_buckets=(a.pad,), forward=gm.forward_scan,
                        donate=a.donate, chunk=a.chunk)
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
