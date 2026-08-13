"""Equivalence + speed: `model.forward_scan` vs the reference `_forward_cached`.

Runs both through the same `driver.Decoder` on the same prompts and requires identical
greedy token IDs. This is the Stage 2 gate in miniature; `golden.py` is the full one.
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "extract"))

import jax
import jax.numpy as jnp

import run_forward
from needle2.gpu.driver import Decoder, peak_gpu_mb
from needle2.gpu.model import forward_scan

PROMPTS = [
    "What is the capital of France?",
    "Set a timer for 15 minutes",
    "Explain gravity in one sentence.",
    "Repeat after me: " + "ha " * 20,
]
MAX_NEW = 40


def main():
    params, config, cfg, tok = run_forward.load_all()
    print(f"backend: {jax.default_backend()}  {jax.devices()}")

    arms = {}
    for name, fwd in (("reference", None), ("scan", forward_scan)):
        t0 = time.perf_counter()
        dec = Decoder(params, config, max_len=320, pad_buckets=(128,), forward=fwd)
        outs, t_compile = [], None
        for p in PROMPTS:
            ids = tok.encode(run_forward.chat_prompt(p))
            s = time.perf_counter()
            outs.append(dec.greedy(ids, MAX_NEW))
            if t_compile is None:
                t_compile = time.perf_counter() - s
        stats = dec.time_steps(tok.encode(run_forward.chat_prompt(PROMPTS[0])),
                               warm=3, steps=25)
        arms[name] = (outs, stats, t_compile, peak_gpu_mb())
        print(f"\n{name:>10s}: first-call {t_compile:6.1f} s   "
              f"step {stats['step_ms_median']:6.2f} ms  "
              f"({1000 / stats['step_ms_median']:6.1f} tok/s)  "
              f"peak {peak_gpu_mb():.0f} MB")
        print(f"{'':>10s}  total wall {time.perf_counter() - t0:.1f} s")

    ref_out, scan_out = arms["reference"][0], arms["scan"][0]
    ok = True
    for p, a, b in zip(PROMPTS, ref_out, scan_out):
        same = a == b
        ok &= same
        print(f"\n  [{'OK ' if same else 'DIFF'}] {p[:44]!r}")
        if not same:
            i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]),
                     min(len(a), len(b)))
            print(f"        first divergence at step {i}: ref {a[i:i+3]} vs scan {b[i:i+3]}")
            print(f"        ref : {tok.decode([t for t in a if t != 1])[:70]!r}")
            print(f"        scan: {tok.decode([t for t in b if t != 1])[:70]!r}")

    r, s = arms["reference"][1]["step_ms_median"], arms["scan"][1]["step_ms_median"]
    print(f"\n  parity: {'PASS' if ok else 'FAIL'}")
    print(f"  step:   reference {r:.2f} ms -> scan {s:.2f} ms   ({r / s:.2f}x)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
