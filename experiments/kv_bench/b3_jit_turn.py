"""B3 addendum 2 — how much of the Orin turn is compilable overhead?

`b3_reflex.py` reports KV+JF at 1,805 ms/turn, of which **1,442 ms is prefill**: 650 ms of
encoder plus 792 ms of cross-K/V projection. Neither is jitted. `b3_prefill_jit.py` already
showed the encoder alone is 3.7x off at 640 tokens; `cross_kv` is the same shape of problem
(eight eager einsums over a fixed (L, enc, H, hd) layout, shape-stable by construction).

So the question this answers is the operational one: **is the 1.8 s turn a device limit or an
implementation limit?** Same 24 turns, same checkpoint, same grammar, KV+JF only, measured
twice — once through the eager prefill path `b3_reflex.py` used, once with both prefill
halves jitted. Decode is identical in both arms (`extend` was already jitted), so any
difference is compilable overhead and nothing else.

Note on warm-up: both arms are warmed before timing, and the eager arm cannot be warmed
*further* — an un-jitted `model.apply` re-dispatches every op on every call. "Warm" and
"compiled" are different things, and only the second one is worth milliseconds here.

    NEEDLE_CKPT=~/needle-weights/reflex_signature_best.pkl \
    NEEDLE_SP=~/needle-weights/needle.model \
    ../../.venv/bin/python b3_jit_turn.py [n_items]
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
import numpy as np  # noqa: E402

from kv_model import KVNeedle, _zcrms, F32  # noqa: E402
from needle_llg import NeedleLLG  # noqa: E402
from bench import kv_jf  # noqa: E402
from b3_reflex import load_items, ENC_PAD, MAX_DEC  # noqa: E402
import reflex_spec as R  # noqa: E402
from needle.model.architecture import make_padding_mask  # noqa: E402
from needle.model.run import _build_encoder_input  # noqa: E402
from needle.dataset.dataset import DEFAULT_MAX_ENC_LEN  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def make_jit_prefill(kv):
    """Jitted encoder + cross-K/V. Same math as KVNeedle.encode/cross_kv, no eager dispatch.

    The encoder input is already padded to enc_max, so the `pad` branch in the eager
    cross_kv is dead here and the whole thing is one fixed-shape graph.
    """
    @jax.jit
    def enc_fn(params, enc_input, src_mask):
        return kv.model.apply({"params": params}, enc_input, src_mask=src_mask, method="encode")

    @jax.jit
    def cross_fn(enc_out, enc_mask):
        e = jnp.asarray(enc_out[0], F32)
        enc = e.shape[0]
        valid = enc_mask[0, 0, 0]
        ck = jnp.einsum("ed,ldk->lek", e, kv.cWk).reshape(kv.L, enc, kv.KV, kv.hd)
        cv = jnp.einsum("ed,ldk->lek", e, kv.cWv).reshape(kv.L, enc, kv.KV, kv.hd)
        ck = _zcrms(ck, kv.ckn[:, None, None, :])
        ck = jnp.repeat(ck, kv.rep, axis=2)
        cv = jnp.repeat(cv, kv.rep, axis=2)
        bias = jnp.where(valid, 0.0, -1e30)
        return ck, cv, bias

    def prefill(query, tools):
        toks = _build_encoder_input(kv.tok, query, tools, DEFAULT_MAX_ENC_LEN)
        real = len(toks)
        toks = toks[:kv.enc_max] + [kv.tok.pad_token_id] * max(0, kv.enc_max - real)
        enc_input = jnp.array([toks])
        src_mask = make_padding_mask(enc_input, kv.tok.pad_token_id)
        t = time.perf_counter()
        eo, em = enc_fn(kv.params, enc_input, src_mask)
        jnp.asarray(eo).block_until_ready()
        t_enc = time.perf_counter() - t
        t = time.perf_counter()
        ck, cv, bias = cross_fn(eo, em)
        jnp.asarray(ck).block_until_ready()
        t_cross = time.perf_counter() - t
        return (eo, em, ck, cv, bias, min(real, kv.enc_max), t_enc, t_cross)

    return prefill


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    items = load_items(n)
    kv = KVNeedle(max_dec=MAX_DEC, enc_max=ENC_PAD)
    nl = NeedleLLG(max_gen=MAX_DEC, grammar_lark=R.build_union_grammar(),
                   enc_pad=ENC_PAD, prefix=R.PREFIX)
    jit_prefill = make_jit_prefill(kv)

    print("warmup (compiling extend shapes + both prefill paths)…", flush=True)
    t = time.perf_counter()
    eo, em, _ = kv.encode(items[0]["query"], items[0]["tools"])
    ck, cv, cbias = kv.cross_kv(eo, em)
    kc, vc = kv.fresh_cache()
    for mm in range(1, 25):
        kv.extend(list(range(mm)), 0, kc, vc, ck, cv, cbias)
    kv_jf(kv, nl, ck, cv, cbias)
    jit_prefill(items[0]["query"], items[0]["tools"])
    print(f"warmup {time.perf_counter() - t:.1f}s\n", flush=True)

    rows = []
    for i, it in enumerate(items):
        q, tools = it["query"], it["tools"]

        t = time.perf_counter(); eo, em, enc_len = kv.encode(q, tools); e_enc = time.perf_counter() - t
        t = time.perf_counter(); ck, cv, cbias = kv.cross_kv(eo, em)
        jnp.asarray(ck).block_until_ready(); e_cross = time.perf_counter() - t
        _txt, gen, passes, e_dec = kv_jf(kv, nl, ck, cv, cbias)

        eo2, em2, ck2, cv2, cb2, _len, j_enc, j_cross = jit_prefill(q, tools)
        txt2, gen2, passes2, j_dec = kv_jf(kv, nl, ck2, cv2, cb2)

        rows.append({"enc_len": enc_len,
                     "eager": {"enc": e_enc * 1e3, "cross": e_cross * 1e3, "dec": e_dec * 1e3},
                     "jit": {"enc": j_enc * 1e3, "cross": j_cross * 1e3, "dec": j_dec * 1e3},
                     "same_text": txt2 == _txt, "tokens": len(gen2), "passes": passes2})
        r = rows[-1]
        print(f"  [{i + 1}/{len(items)}] enc={enc_len:4d}  "
              f"eager {sum(r['eager'].values()):7.0f} ms  ->  jit {sum(r['jit'].values()):6.0f} ms"
              f"   ({'same' if r['same_text'] else 'DIFF'})", flush=True)

    def agg(arm, key):
        return st.mean(r[arm][key] for r in rows)

    out = {"n": len(rows), "same_text": sum(r["same_text"] for r in rows),
           "mean_tokens": st.mean(r["tokens"] for r in rows),
           "mean_passes": st.mean(r["passes"] for r in rows)}
    for arm in ("eager", "jit"):
        out[arm] = {k: agg(arm, k) for k in ("enc", "cross", "dec")}
        out[arm]["total"] = sum(out[arm].values())
    with open(os.path.join(HERE, "b3_jit_turn.json"), "w") as f:
        json.dump(out, f, indent=1)

    print(f"\n{'arm':6} {'encoder':>9} {'cross-KV':>9} {'decode':>8} {'TOTAL':>9}")
    for arm in ("eager", "jit"):
        a = out[arm]
        print(f"{arm:6} {a['enc']:9.0f} {a['cross']:9.0f} {a['dec']:8.0f} {a['total']:9.0f}")
    print(f"\nprefill {out['eager']['enc'] + out['eager']['cross']:.0f} -> "
          f"{out['jit']['enc'] + out['jit']['cross']:.0f} ms  "
          f"({(out['eager']['enc'] + out['eager']['cross']) / (out['jit']['enc'] + out['jit']['cross']):.1f}x)")
    print(f"turn    {out['eager']['total']:.0f} -> {out['jit']['total']:.0f} ms  "
          f"({out['eager']['total'] / out['jit']['total']:.1f}x)")
    print(f"identical output on {out['same_text']}/{out['n']} turns")


if __name__ == "__main__":
    main()
