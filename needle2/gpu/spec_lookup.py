"""Is prompt-lookup speculative decoding worth it for Needle 2? -- an exact study.

    ./needle2/extract/gpu.sh -m needle2.gpu.spec_lookup [--time] [--k 2,4,8] [--ngram 1,2,3]

Single-stream decode is 465 tok/s and every arithmetic lever has been measured against it:
bf16 0.4%, cuDNN 2%, right-sizing `max_len` 3%, the FWHT swap 0%. The port's standing
conclusion is that batch 1 is bound by ~1,600 kernel launches per token and only
one-kernel-per-layer changes that.

All true, and all beside a second point: **at batch 1 the GPU is idle.** 136 MFLOP in
2.15 ms is ~0.08% of a 4090. `bench_serving` measures a B=8 step at 2.44 ms against a B=1
step at 2.15 ms -- 8x the work for 1.13x the time. Whatever is fixed about the step is
fixed with respect to *work*, so work is nearly free and only *steps* are expensive.

Speculative decoding spends that idle compute to reduce steps. Propose k tokens, verify
them in one forward, keep the longest correct prefix. Output is bit-identical to greedy
by construction: a proposed token is kept only where it equals the token the model would
have produced anyway, so this is not an approximation and does not touch the golden gate.

**Prompt-lookup needs no draft model at all.** Take the last n tokens of the sequence,
find their most recent earlier occurrence, and propose whatever followed it. On this
workload that should be unusually strong: the model is tool-call post-trained and emits
argument keys, tool names and JSON punctuation copied verbatim out of the `<tools>` schema
sitting in its own prompt.

The acceptance numbers here are **exact, not estimated**. Verification accepts a proposed
token only when it matches what greedy actually produced, and the golden set *is* what
greedy actually produced -- so replaying the lookup against those token IDs measures the
real acceptance rate, not a proxy for it.

`--time` adds the other half: what a k-token verify step actually costs on the GPU
relative to a 1-token step. Speedup is `tokens_per_step / cost_ratio`, and both halves are
measured here.
"""
import argparse
import json

import numpy as np

from needle2.gpu import golden as G


def lookup_propose(seq, p, n, k):
    """Propose up to `k` tokens to follow `seq[:p]` by matching its last `n` tokens.

    Most recent occurrence wins: later context is more predictive of what comes next than
    an earlier one, and for copied JSON keys the nearest match is usually the schema entry
    currently being emitted.
    """
    if p < n:
        return []
    needle = seq[p - n:p]
    for j in range(p - n - 1, -1, -1):
        if seq[j:j + n] == needle:
            return seq[j + n:j + n + k]
    return []


def simulate(seq, start, n, k):
    """Replay greedy generation with prompt-lookup speculation. Returns (steps, tokens).

    Each step always yields the model's own next token (correct by definition) plus every
    proposed token that matches what greedy produced. One forward pass per step.
    """
    p, steps = start, 0
    while p < len(seq):
        prop = lookup_propose(seq, p, n, k)
        acc = 0
        while acc < len(prop) and p + acc < len(seq) and prop[acc] == seq[p + acc]:
            acc += 1
        # The verify pass covers positions p .. p+acc: the model emits position p itself,
        # and each matching proposal removes one future step.
        p += acc + 1
        steps += 1
    return steps, len(seq) - start


def time_verify(ks, max_len=128, reps=30):
    """Cost of a k-token forward at batch 1, relative to a 1-token decode step.

    This is the shape a verify pass runs at. Whether the *mask* for a mid-sequence
    multi-token block is right is a separate question (`_attn_5d` builds it from
    `key_valid` plus causality, and top-left alignment is the trap the flash notes
    record); shape and cost are what this measures.
    """
    import pathlib
    import sys
    import time
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "extract"))
    import jax
    import jax.numpy as jnp
    import run_forward
    from needle2.gpu.driver import Decoder
    from needle2.gpu.model import forward_scan

    params, config, _c, _t = run_forward.load_all()
    out = {}
    for k in ks:
        d = Decoder(params, config, max_len=max_len, pad_buckets=(max(k, 8),),
                    forward=forward_scan)
        kc, vc = d._empty_cache(1)
        pos = 32
        kvalid = np.zeros((1, max_len), bool)
        kvalid[:, :pos] = True
        hist = np.zeros((1, max_len), np.int32)
        hv = np.zeros((1, max_len), bool)
        hv[:, :pos] = True
        toks = jnp.zeros((1, k), jnp.int32)
        args = (d.params, d.dcfg, toks, kc, vc, jnp.asarray(pos, jnp.int32),
                d.cos, d.sin, jnp.asarray(kvalid))
        kw = dict(hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
        jax.block_until_ready(d.fwd(*args, **kw))
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            jax.block_until_ready(d.fwd(*args, **kw))
            ts.append((time.perf_counter() - t0) * 1e3)
        out[k] = float(np.median(ts))
        del d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ngram", default="1,2,3")
    ap.add_argument("--k", default="2,4,8,16")
    ap.add_argument("--time", action="store_true",
                    help="also measure GPU cost of a k-token verify step")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    g = json.loads(G.golden_path(backend="gpu").read_text())
    cases = g["cases"]
    ngrams = [int(x) for x in a.ngram.split(",")]
    ks = [int(x) for x in a.k.split(",")]

    groups = {"tool-call": [n for n in cases if n.startswith("tool")],
              "plain chat": [n for n in cases if n.startswith("plain")],
              "all": list(cases)}

    print(f"golden set: {len(cases)} generations, max_new={g['max_new']}")
    print("\ntokens per forward pass (1.00 = no speculation), exact replay:\n")
    header = f"{'workload':<12}{'n':>3}" + "".join(f"{'k=' + str(k):>9}" for k in ks)
    print(header)
    print("-" * len(header))

    best = {}
    rows = []
    for label, names in groups.items():
        for n in ngrams:
            cells = []
            for k in ks:
                st = tk = 0
                for name in names:
                    seq = cases[name]["prompt_ids"] + cases[name]["tokens"]
                    s, t = simulate(seq, len(cases[name]["prompt_ids"]), n, k)
                    st += s
                    tk += t
                rate = tk / st
                cells.append(rate)
                rows.append({"workload": label, "ngram": n, "k": k, "tok_per_step": rate})
                if rate > best.get(label, (0,))[0]:
                    best[label] = (rate, n, k)
            print(f"{label:<12}{n:>3}" + "".join(f"{c:>9.2f}" for c in cells))
        print()

    if a.time:
        print("GPU cost of a k-token verify step at batch 1 (max_len=128):\n")
        t = time_verify(sorted(set([1] + ks)))
        base = t[1]
        print(f"{'k':>4}{'ms':>9}{'vs k=1':>9}")
        print("-" * 22)
        for k in sorted(t):
            print(f"{k:>4}{t[k]:>9.3f}{t[k] / base:>9.2f}x")

        print("\nnet single-stream speedup = tokens/step / cost ratio:\n")
        print(f"{'workload':<12}{'best n,k':>10}{'tok/step':>10}{'cost':>8}"
              f"{'net':>8}{'tok/s':>9}")
        print("-" * 57)
        for label, (rate, n, k) in best.items():
            net = rate / (t[k] / base)
            print(f"{label:<12}{f'{n},{k}':>10}{rate:>10.2f}{t[k] / base:>7.2f}x"
                  f"{net:>7.2f}x{465 * net:>9,.0f}")

    if a.out:
        import pathlib
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
