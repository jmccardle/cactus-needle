"""B3 addendum — prefill curve, eager vs jitted encoder.

`b3_reflex.py` arm P measures prefill the way `bench.py` does: `model.apply(..., method=
"encode")`, un-jitted. On the Orin that comes out nearly flat in sequence length (~824 ms
at 128 tokens, ~1331 ms at 1024) — 8x the tokens for 1.6x the time. A 26M-param encoder
cannot be doing 800 ms of arithmetic on 128 tokens, so the eager path is **dispatch-bound**:
wall time is Python/XLA op launches across 12 layers, not FLOPs.

That matters because it silently answers B3's question the wrong way. If prefill is flat,
ToolRAG-style prefill savings buy nothing — but only because the implementation wastes
prefill uniformly. Under a jitted encoder (the only thing a real host would ship) the curve
should recover its compute shape, and the honest prefill-vs-decode comparison is the jitted
one.

Run alone — nothing else on the CPU:

    NEEDLE_CKPT=~/needle-weights/reflex_signature_best.pkl \
    NEEDLE_SP=~/needle-weights/needle.model \
    ../../.venv/bin/python b3_prefill_jit.py
"""
import json
import os
import statistics as st
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llguidance_poc"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from kv_model import KVNeedle  # noqa: E402
import reflex_spec as R  # noqa: E402
from needle.model.architecture import make_padding_mask  # noqa: E402
from needle.model.run import _build_encoder_input  # noqa: E402
from needle.dataset.dataset import DEFAULT_MAX_ENC_LEN  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BUCKETS = [128, 256, 384, 512, 640, 768, 896, 1024]
REPEATS = 5


def main():
    kv = KVNeedle(max_dec=64, enc_max=1024)
    tools = R.render_signature_json()

    @jax.jit
    def enc_jit(params, enc_input, src_mask):
        return kv.model.apply({"params": params}, enc_input,
                              src_mask=src_mask, method="encode")

    rows = {}
    for L in BUCKETS:
        toks = _build_encoder_input(kv.tok, "measure prefill", tools, DEFAULT_MAX_ENC_LEN)
        toks = toks[:L] + [kv.tok.pad_token_id] * max(0, L - len(toks))
        enc_input = jnp.array([toks])
        src_mask = make_padding_mask(enc_input, kv.tok.pad_token_id)

        def eager():
            return kv.model.apply({"params": kv.params}, enc_input,
                                  src_mask=src_mask, method="encode")

        def jitted():
            return enc_jit(kv.params, enc_input, src_mask)

        out = {}
        for label, fn in (("eager", eager), ("jit", jitted)):
            t0 = time.perf_counter()
            eo, _ = fn()
            jnp.asarray(eo).block_until_ready()
            compile_s = time.perf_counter() - t0
            ts = []
            for _ in range(REPEATS):
                t = time.perf_counter()
                eo, _ = fn()
                jnp.asarray(eo).block_until_ready()
                ts.append((time.perf_counter() - t) * 1000)
            out[label] = {"ms": st.median(ts), "min_ms": min(ts), "first_s": compile_s}
        rows[L] = out
        print(f"  pad={L:5d}  eager {out['eager']['ms']:8.1f} ms   "
              f"jit {out['jit']['ms']:8.1f} ms   "
              f"speedup {out['eager']['ms'] / out['jit']['ms']:5.1f}x", flush=True)

    base = rows[BUCKETS[0]]
    print(f"\nscaling 128 -> 1024 tokens (8x sequence):")
    for label in ("eager", "jit"):
        print(f"  {label:6} {base[label]['ms']:8.1f} -> {rows[1024][label]['ms']:8.1f} ms  "
              f"({rows[1024][label]['ms'] / base[label]['ms']:.2f}x)")

    with open(os.path.join(HERE, "b3_prefill_jit.json"), "w") as f:
        json.dump({"env": {"backend": jax.default_backend()},
                   "curve": {str(k): v for k, v in rows.items()}}, f, indent=1)
    print("\nwrote b3_prefill_jit.json")


if __name__ == "__main__":
    main()
