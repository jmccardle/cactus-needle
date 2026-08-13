"""B3 — Orin regime measurement on the JMFTS reflex surface.

`bench.py` answers the *base* model question `CROSS_POLLINATION.md` §7.1 asks: does KV+JF
land in the CPU column or the 4090 column. This answers the question `jmfts-needle`
ROADMAP §12 B3 actually asks, which is one step further on:

  > Extend it to **our fine-tuned model at realistic tool-set sizes** … Measure the
  > prefill/decode split, and whether top-k pruning actually buys the turn budget. **This
  > decides whether B2's decode savings or ToolRAG's prefill savings dominate.**

So: our reflex checkpoint, the 15-verb surface at its real 662-token size, and turns drawn
from the R3-calibrated test set rather than 8-word toy commands.

Four arms:

  P  **prefill curve** — encoder ms vs padded encoder length. The one number that turns
     R3's turn-length distribution (p50 71, p75 346, p90 1264 tokens) into a latency
     distribution, and the denominator for the pruning question.
  D  **decode, 4 configs** — stock / KV / JF / KV+JF, same axes as `bench.py`, so the
     ratios are directly comparable to the CPU and 4090 columns in `GPU_NOTES.md` §4.
  S  **turn split** — prefill ms vs decode ms per config. Which half of the turn is worth
     optimizing is *the* B2-vs-ToolRAG question, and it is just this ratio.
  R  **pruning** — what showing fewer verbs buys, in encoder tokens and in prefill ms.
     Held at oracle ordering (gold first): R2 already measured that real ranking on this
     surface is 0.314 recall@1, so this arm prices the *upside* pruning could ever have.

Run (on the device):

    NEEDLE_CKPT=~/needle-weights/reflex_signature_best.pkl \
    NEEDLE_SP=~/needle-weights/needle.model \
    ../../.venv/bin/python b3_reflex.py [n_items]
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

from kv_model import KVNeedle  # noqa: E402
from needle_llg import NeedleLLG  # noqa: E402
from bench import kv_free, kv_jf  # noqa: E402  (same drivers as step 1 — comparability)
import reflex_spec as R  # noqa: E402
from needle.model.architecture import make_padding_mask  # noqa: E402
from needle.model.run import _build_encoder_input  # noqa: E402
from needle.dataset.dataset import DEFAULT_MAX_ENC_LEN  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(HERE, "reflex_test_signature.jsonl")
MAX_DEC = 64
# The encoder runs over a single fixed padded shape so it compiles once. That shape is what
# every turn pays for, whatever its real length — so it is a latency knob, not a detail.
# Override to price shape-bucketing: JMFTS_ENC_PAD=768 fits the median 649-token turn.
ENC_PAD = int(os.environ.get("JMFTS_ENC_PAD", 1024))
BUCKETS = [128, 256, 384, 512, 640, 768, 896, 1024]
PRUNE_K = [15, 8, 5, 3]
REPEATS = 3


def now():
    return time.perf_counter()


def load_items(n):
    items = [json.loads(l) for l in open(TEST)]
    # Spread across the turn-length distribution rather than taking the head: R3's whole
    # point is that the tail is where the encoder budget breaks.
    items.sort(key=lambda d: len(d["query"]))
    if n >= len(items):
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def gold_name(item):
    try:
        return json.loads(item["answers"])[0]["name"]
    except Exception:
        return None


# ---------------------------------------------------------------- arm P: prefill curve
def prefill_curve(kv):
    """Encoder-only forward at each padded length. Eager (un-jitted) apply, exactly as the
    decode arms call it — so these ms are the ones the split in arm S is made of."""
    out = {}
    filler = json.loads(R.render_signature_json())
    for L in BUCKETS:
        toks = _build_encoder_input(kv.tok, "measure prefill",
                                    json.dumps(filler, separators=(",", ":")),
                                    DEFAULT_MAX_ENC_LEN)
        toks = toks[:L] + [kv.tok.pad_token_id] * max(0, L - len(toks))
        enc_input = jnp.array([toks])
        src_mask = make_padding_mask(enc_input, kv.tok.pad_token_id)
        run = lambda: kv.model.apply({"params": kv.params}, enc_input,
                                     src_mask=src_mask, method="encode")
        eo, _ = run()
        jnp.asarray(eo).block_until_ready()          # compile / warm
        ts = []
        for _ in range(REPEATS):
            t = now()
            eo, _ = run()
            jnp.asarray(eo).block_until_ready()
            ts.append((now() - t) * 1000)
        out[L] = {"ms": st.median(ts), "min_ms": min(ts)}
        print(f"  prefill pad={L:5d}  {out[L]['ms']:8.1f} ms", flush=True)
    return out


def bucket_for(n_tok):
    for b in BUCKETS:
        if n_tok <= b:
            return b
    return BUCKETS[-1]


# ------------------------------------------------- arms D + S: decode and the turn split
def decode_arms(kv, nl, items):
    acc = {c: {"prefill_s": [], "gen_s": [], "passes": [], "tokens": [], "texts": []}
           for c in ["stock", "kv", "jf", "kv_jf"]}
    enc_lens = []

    for idx, it in enumerate(items):
        q, tools = it["query"], it["tools"]

        t = now(); eo, em, enc_len = kv.encode(q, tools); t_enc = now() - t
        t = now(); ck, cv, cbias = kv.cross_kv(eo, em)
        jnp.asarray(ck).block_until_ready(); t_cross = now() - t
        enc_lens.append(enc_len)

        r = nl.gen_unconstrained(eo, em)
        _rec(acc["stock"], t_enc, r["ms"] / 1000, r["passes"], r["tokens"], r["text"])

        r = nl.gen_constrained(eo, em)
        _rec(acc["jf"], t_enc, r["ms"] / 1000, r["passes"], r["tokens"], r["text"])

        txt, gen, passes, dt = kv_free(kv, ck, cv, cbias)
        _rec(acc["kv"], t_enc + t_cross, dt, passes, len(gen), txt)

        txt, gen, passes, dt = kv_jf(kv, nl, ck, cv, cbias)
        _rec(acc["kv_jf"], t_enc + t_cross, dt, passes, len(gen), txt)

        print(f"  [{idx + 1}/{len(items)}] enc={enc_len:4d} "
              f"stock={acc['stock']['gen_s'][-1] * 1000:7.0f} "
              f"kv={acc['kv']['gen_s'][-1] * 1000:6.0f} "
              f"jf={acc['jf']['gen_s'][-1] * 1000:7.0f} "
              f"kv_jf={acc['kv_jf']['gen_s'][-1] * 1000:6.0f} ms  {txt[:60]}", flush=True)
    return acc, enc_lens


def _rec(a, prefill_s, gen_s, passes, tokens, text):
    a["prefill_s"].append(prefill_s)
    a["gen_s"].append(gen_s)
    a["passes"].append(passes)
    a["tokens"].append(tokens)
    a["texts"].append(text)


def score(texts, items):
    """Parse rate and verb accuracy — a sanity gate, not the point of B3."""
    ok = named = 0
    for txt, it in zip(texts, items):
        try:
            call = json.loads(txt)[0]
        except Exception:
            continue
        ok += 1
        if call.get("name") == gold_name(it):
            named += 1
    n = len(texts)
    return {"parse_rate": ok / n, "name_acc": named / n}


# ------------------------------------------------------------------- arm R: top-k pruning
def pruning_arm(kv, items, curve):
    rows = []
    for k in PRUNE_K:
        toks, buckets = [], []
        for it in items:
            pruned = R.prune_tools_json(it["tools"], k, gold=gold_name(it))
            n = len(_build_encoder_input(kv.tok, it["query"], pruned, DEFAULT_MAX_ENC_LEN))
            toks.append(n)
            buckets.append(bucket_for(n))
        med = st.median(toks)
        # prefill ms if the encoder shape is bucketed to fit (what a real host would do)
        ms = [curve[b]["ms"] for b in buckets]
        rows.append({"k": k, "median_enc_tok": med, "p90_enc_tok": _p(toks, 90),
                     "median_prefill_ms": st.median(ms),
                     "trunc_rate": sum(1 for t in toks if t >= DEFAULT_MAX_ENC_LEN) / len(toks)})
        print(f"  k={k:3d}  median {med:6.0f} tok  p90 {_p(toks, 90):6.0f}  "
              f"prefill {st.median(ms):7.1f} ms", flush=True)
    return rows


def _p(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * q / 100))]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    items = load_items(n)
    grammar = R.build_union_grammar()

    print(f"reflex surface: {len(R.ALL)} verbs, {len(items)} turns, "
          f"enc_pad={ENC_PAD}, max_dec={MAX_DEC}", flush=True)
    print(f"checkpoint: {os.environ.get('NEEDLE_CKPT')}", flush=True)

    t = now()
    kv = KVNeedle(max_dec=MAX_DEC, enc_max=ENC_PAD)
    nl = NeedleLLG(max_gen=MAX_DEC, grammar_lark=grammar, enc_pad=ENC_PAD, prefix=R.PREFIX)
    print(f"load {now() - t:.1f}s", flush=True)

    print("\n== arm P: prefill curve ==", flush=True)
    curve = prefill_curve(kv)

    print("\n== warmup (compiling full-buffer + extend shapes) ==", flush=True)
    t = now()
    eo, em, _ = kv.encode(items[0]["query"], items[0]["tools"])
    ck, cv, cbias = kv.cross_kv(eo, em)
    nl.gen_unconstrained(eo, em)
    nl.gen_constrained(eo, em)
    kc, vc = kv.fresh_cache()
    for mm in range(1, 25):
        kv.extend(list(range(mm)), 0, kc, vc, ck, cv, cbias)
    kv_free(kv, ck, cv, cbias)
    kv_jf(kv, nl, ck, cv, cbias)
    print(f"warmup {now() - t:.1f}s", flush=True)

    print("\n== arms D + S: decode and split ==", flush=True)
    acc, enc_lens = decode_arms(kv, nl, items)

    print("\n== arm R: top-k pruning ==", flush=True)
    prune = pruning_arm(kv, items, curve)

    res = {
        "env": {"backend": jax.default_backend(), "jax": jax.__version__,
                "devices": [str(d) for d in jax.devices()],
                "checkpoint": os.environ.get("NEEDLE_CKPT"),
                "n_verbs": len(R.ALL), "enc_pad": ENC_PAD, "max_dec": MAX_DEC},
        "prefill_curve": {str(k): v for k, v in curve.items()},
        "enc_len": {"median": st.median(enc_lens), "min": min(enc_lens), "max": max(enc_lens),
                    "trunc_rate": sum(1 for x in enc_lens if x >= ENC_PAD) / len(enc_lens)},
        "configs": {}, "pruning": prune,
    }
    for c, a in acc.items():
        pre = 1000 * st.mean(a["prefill_s"])
        gen = 1000 * st.mean(a["gen_s"])
        res["configs"][c] = {
            "prefill_ms": pre, "gen_ms": gen, "total_ms": pre + gen,
            "prefill_share": pre / (pre + gen),
            "gen_tok_s": sum(a["tokens"]) / sum(a["gen_s"]),
            "mean_passes": st.mean(a["passes"]), "mean_tokens": st.mean(a["tokens"]),
            "ms_per_pass": gen / st.mean(a["passes"]),
            **score(a["texts"], items),
        }

    with open(os.path.join(HERE, "b3_reflex_results.json"), "w") as f:
        json.dump(res, f, indent=1)

    print("\n== summary ==")
    hdr = f"{'config':8} {'prefill ms':>11} {'gen ms':>8} {'total ms':>9} {'prefill%':>9} " \
          f"{'gen tok/s':>10} {'passes':>7} {'ms/pass':>8} {'parse':>6} {'name':>6}"
    print(hdr)
    for c in ["stock", "kv", "jf", "kv_jf"]:
        m = res["configs"][c]
        print(f"{c:8} {m['prefill_ms']:11.0f} {m['gen_ms']:8.0f} {m['total_ms']:9.0f} "
              f"{100 * m['prefill_share']:8.0f}% {m['gen_tok_s']:10.1f} "
              f"{m['mean_passes']:7.1f} {m['ms_per_pass']:8.1f} "
              f"{m['parse_rate']:6.2f} {m['name_acc']:6.2f}")
    print(f"\nwrote b3_reflex_results.json")


if __name__ == "__main__":
    main()
