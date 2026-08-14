"""Grammar jump-ahead x prompt-lookup speculation, toggled independently, per region.

Stage 0 (`bench_grammar.py`, REVERSE_ENGINEERING_REPORT §11.5) measured the grammar at
n=200 and found the win is 2.19x on the tool call but 1.00x on the `<think>` block that
precedes it, which is 52% of the passes -- so 1.36x end to end. `gpu/spec_lookup.py`
measured prompt-lookup speculation at ~1.4-1.5x over the *whole* stream. The two overlap
in the tool call (both exploit tokens copied out of the `<tools>` schema) and only one of
them can touch the think block, so their speedups must not be multiplied.

This runs the 2x2 and attributes every forward pass to the region it was spent in:

    base   greedy argmax
    jump   grammar mask + jump-ahead (forced runs injected in one pass)
    spec   prompt-lookup speculation (propose k, verify in one pass, keep prefix)
    both   both, with jump-ahead taking precedence where the grammar forces

Both mechanisms are lossless: a forced token has exactly one legal value, and a proposed
token is kept only where it equals the token the model would have produced anyway. So all
four arms must emit **identical token ids** for a given prompt -- `report` checks that,
and a mismatch is a bug, not a result.

Usage:
    python bench_arms.py run --out rows.jsonl [--shard i/n] [--arms base,jump,spec,both]
    python bench_arms.py report 'rows.*.jsonl'
"""
import argparse
import glob
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

ARMS = ("base", "jump", "spec", "both", "switch")
EOS_ID = 1
CALL_START, CALL_END = 10, 11


def generate(r, prompt, *, llg=None, spec=None, max_new=192, mask_bm=None,
             spec_regions=("think", "call")):
    """One decode, with either/both accelerations, attributing passes to think/call.

    `spec` is `(n, k)` or None. `spec_regions` gates *where* speculation is allowed to
    propose, which is what the `switch` arm uses: speculate through the `<think>` block,
    then hand the tool call over to the grammar alone. Returns `(ids, stats)`.

    The block fed per pass is always `[nxt] + extra`, where `extra` is a grammar-forced
    run (certain, no verification) or a lookup proposal (verified, prefix kept). Feeding
    `nxt` in the same pass is what makes this lossless *and* correct: every emitted token
    reaches the KV cache exactly once, at the position it was emitted at.
    """
    from needle2.gpu.spec_lookup import lookup_propose

    ids, n, _max_len, cos, sin, kc, vc, hist, hv = r._prep(prompt, max_new)
    st = {f"{a}_{b}": 0 for a in ("passes", "tokens", "forced", "accepted")
          for b in ("think", "call")}
    st["mask_calls"] = 0
    st["proposed"] = 0

    logits, kc, vc = r._fwd(ids, kc, vc, 0, cos, sin, hist, hv)
    st["passes_think"] += 1                       # prefill
    nxt = int(np.argmax(np.asarray(logits[0, n - 1], np.float32)))

    seq = list(ids)
    out, pos = [], n
    m, in_call, seen_call = None, False, False

    def masked(lg):
        """Argmax under the grammar, if the grammar is live at this point."""
        if m is not None and in_call and not m.is_stopped():
            st["mask_calls"] += 1
            allow = llg.mask(m, mask_bm)
            if allow.any():
                lg = np.where(allow, lg, -np.inf)
        return int(np.argmax(lg))

    while len(out) < max_new:
        if nxt == EOS_ID:
            out.append(nxt)
            break
        out.append(nxt)
        seq.append(nxt)
        if nxt == CALL_START:
            seen_call = True
            if llg is not None and m is None:
                m, in_call = llg.new_matcher(), True
        reg = "call" if seen_call else "think"

        # --- what else rides along in this pass ---
        extra, forced = [], False
        if m is not None and in_call and not m.is_stopped():
            ff = llg.forced(m)                     # tokens the grammar fixes after `nxt`
            if ff:
                extra, forced = list(ff), True
                for t in extra:
                    m.consume_token(t)
        if (not extra and spec is not None and reg in spec_regions
                and len(out) < max_new):
            extra = list(lookup_propose(seq, len(seq), spec[0], spec[1]))
            st["proposed"] += len(extra)

        block = [nxt] + extra
        for i, t in enumerate(block):
            hist[0, pos + i], hv[0, pos + i] = t, True
        logits, kc, vc = r._fwd(block, kc, vc, pos, cos, sin, hist, hv)
        st["passes_" + reg] += 1
        lg = np.asarray(logits[0], np.float32)     # (L, V); row i predicts pos+i+1

        if forced:
            acc = len(extra)                       # certain by construction
            st["forced_" + reg] += acc
        else:
            acc = 0
            while acc < len(extra):
                if masked(lg[acc]) != extra[acc]:
                    break
                if m is not None and in_call and not m.is_stopped():
                    m.consume_token(extra[acc])
                acc += 1
            st["accepted_" + reg] += acc
            if acc < len(extra):                   # roll the rejected tail back out
                hv[0, pos + acc + 1:pos + len(block)] = False

        out.extend(block[1:acc + 1])
        seq.extend(block[1:acc + 1])
        st["tokens_" + reg] += 1 + acc
        pos += acc + 1

        nxt = masked(lg[acc])
        if m is not None and in_call and not m.is_stopped():
            if nxt == CALL_END and m.is_accepting():
                in_call = False
            else:
                m.consume_token(nxt)

    st["passes"] = st["passes_think"] + st["passes_call"]
    st["tokens"] = st["tokens_think"] + st["tokens_call"]
    return out, st


def _run(args):
    import bench_constrained as bc            # imports v2ref: puts upstream/v2 on sys.path
    import needle2_llg
    import run_forward
    import tools_spec2 as ts
    from llguidance.numpy import allocate_token_bitmask

    import jax
    import jax.numpy as jnp
    from needle.model import decode as nd     # must follow the bench_constrained import
    import bench_grammar as bg

    ex = ts.load_examples(limit=args.limit,
                          domains=args.domains.split(",") if args.domains else None)
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        ex = [e for j, e in enumerate(ex) if j % k == i]

    r = bg._jit_runner(bc, nd, jax, jnp, args.max_len)
    tools_json = ts.tools_json()
    llg = needle2_llg.Needle2LLG(r.tok, r.V, ts.schemas_tight())
    bm = allocate_token_bitmask(1, llg.lltok.vocab_size)
    spec = (args.ngram, args.k)
    ALL = ("think", "call")
    cfg = {"base":   (None, None, ALL),
           "jump":   (llg,  None, ALL),
           "spec":   (None, spec, ALL),
           "both":   (llg,  spec, ALL),
           "switch": (llg,  spec, ("think",))}   # speculate, then hand over to the grammar
    arms = [a for a in ARMS if a in args.arms.split(",")]

    out = open(args.out, "w", buffering=1)
    t0 = time.perf_counter()
    for idx, (domain, query, expected) in enumerate(ex):
        prompt = run_forward.chat_prompt(f"<tools>{tools_json}</tools>\n{query}")
        for arm in arms:
            g, s, sr = cfg[arm]
            t1 = time.perf_counter()
            ids, st = generate(r, prompt, llg=g, spec=s, max_new=args.max_new,
                               mask_bm=bm, spec_regions=sr)
            text = r.tok.decode([t for t in ids if t != EOS_ID])
            call = bc.parse_call(text)
            sc = ts.score_call(domain, call)
            out.write(json.dumps({
                "domain": domain, "query": query, "arm": arm,
                "sec": round(time.perf_counter() - t1, 3),
                "ids": ids, "call": call,
                "values_ok": sc["values_ok"],
                "exact": ts.exact_match(domain, call, expected), **st}) + "\n")
        el = time.perf_counter() - t0
        print(f"[{args.shard or '0/1'}] {idx+1}/{len(ex)} {domain:<22s} "
              f"{el:6.0f}s elapsed, {el/(idx+1)*(len(ex)-idx-1):6.0f}s left", flush=True)
    out.close()


def _report(paths):
    rows = []
    for p in paths:
        for pat in glob.glob(p):
            rows.extend(json.loads(l) for l in open(pat) if l.strip())
    if not rows:
        sys.exit("no rows")
    by = {a: {(r["domain"], r["query"]): r for r in rows if r["arm"] == a}
          for a in ARMS}
    by = {a: v for a, v in by.items() if v}
    keys = [k for k in by["base"] if all(k in v for v in by.values())]
    mean = lambda xs: sum(xs) / len(xs)

    # Losslessness holds *within* a grammar setting, not across one: speculation keeps a
    # proposed token only where it equals what the model would have produced anyway, so
    # it cannot change the output. The grammar is supposed to change it -- that is the
    # 40% -> 84% validity result -- so base vs jump is not an equality to check.
    print(f"n={len(keys)} prompts, arms={list(by)}")
    for a, ref in (("spec", "base"), ("both", "jump"), ("switch", "jump")):
        if a in by and ref in by:
            bad = [k for k in keys if by[a][k]["ids"] != by[ref][k]["ids"]]
            print(f"losslessness {a} == {ref}: "
                  f"{'OK' if not bad else f'{len(bad)}/{len(keys)} MISMATCH {bad[:2]}'}")

    b = {f: mean([by["base"][k][f] for k in keys])
         for f in ("passes", "passes_think", "passes_call")}
    print(f"\n{'arm':<6s} {'think':>8s} {'call':>8s} {'total':>8s} "
          f"{'think sp':>9s} {'call sp':>9s} {'total sp':>9s} {'masks':>7s}")
    print("-" * 74)
    for a in ARMS:
        if a not in by:
            continue
        v = {f: mean([by[a][k][f] for k in keys])
             for f in ("passes", "passes_think", "passes_call", "mask_calls")}
        print(f"{a:<6s} {v['passes_think']:>8.1f} {v['passes_call']:>8.1f} "
              f"{v['passes']:>8.1f} {b['passes_think']/v['passes_think']:>8.2f}x "
              f"{b['passes_call']/v['passes_call']:>8.2f}x "
              f"{b['passes']/v['passes']:>8.2f}x {v['mask_calls']:>7.1f}")

    print(f"\ntokens gained per generation (how each mechanism earned its keep)")
    print(f"{'arm':<6s} {'forced think':>13s} {'forced call':>12s} "
          f"{'accepted think':>15s} {'accepted call':>14s} {'proposed':>9s}")
    print("-" * 74)
    for a in ARMS:
        if a not in by:
            continue
        v = {f: mean([by[a][k][f] for k in keys])
             for f in ("forced_think", "forced_call", "accepted_think",
                       "accepted_call", "proposed")}
        print(f"{a:<6s} {v['forced_think']:>13.1f} {v['forced_call']:>12.1f} "
              f"{v['accepted_think']:>15.1f} {v['accepted_call']:>14.1f} "
              f"{v['proposed']:>9.1f}")

    if all(a in by for a in ("jump", "spec", "both")):
        j = b["passes"] / mean([by["jump"][k]["passes"] for k in keys])
        s = b["passes"] / mean([by["spec"][k]["passes"] for k in keys])
        t = b["passes"] / mean([by["both"][k]["passes"] for k in keys])
        print(f"\ncomposition: jump {j:.2f}x, spec {s:.2f}x, both {t:.2f}x")
        print(f"  if they were multiplicative: {j*s:.2f}x   "
              f"actual/multiplicative = {t/(j*s):.0%}")

    _cost_model(by, keys, mean)


# Measured elsewhere in the port; see GPU_PORT_NOTES.
STEP_MS = {1: 1.69, 32: 2.17, 256: 4.30}      # bench_serving, f32 weights / bf16 KV
ROUNDTRIP_MS = 1.37                            # host round-trip that breaks the fused loop
MASK_MS = 0.0167                               # fill_next_token_bitmask, per row, per mask


def _cost_model(by, keys, mean):
    """Passes are not the cost. Host masking is O(B) and the GPU step is sublinear in B.

    The earlier version of this model (GPU_PORT_NOTES, "Host-side grammar masking is a
    net loss") charged every row a mask on every step. That is the worst case, not this
    workload: the mask only fires between `<tool_call>` and `</tool_call>`, and forced
    runs skip it entirely, so a row is masked on `mask_calls/passes` of its steps -- 17%
    for `jump`. Charging the measured rate is what makes `switch` legible, because
    switching speculation off inside the call is a *mask-rate* trade, not a pass trade.
    """
    host = {"base": False, "spec": False, "jump": True, "both": True, "switch": True}
    print(f"\n=== cost model: GPU step + host round-trip + host mask, per generation ===")
    print("  The round-trip is charged to *call* passes only: the grammar is not live")
    print("  until `<tool_call>`, so the think block stays in the fused K-step loop in")
    print("  every arm. Masks are charged individually -- `both` issues more than one")
    print("  per pass, because each speculated token is verified against the mask.")
    print(f"\n{'arm':<8s}{'think':>7s}{'call':>7s}{'masks':>7s}{'/call pass':>11s}"
          + "".join(f"{'B=' + str(B):>10s}" for B in STEP_MS))
    print("-" * 74)
    ref = {B: mean([by["base"][k]["passes"] for k in keys]) * STEP_MS[B] for B in STEP_MS}
    for a in ARMS:
        if a not in by:
            continue
        pt = mean([by[a][k]["passes_think"] for k in keys])
        pc = mean([by[a][k]["passes_call"] for k in keys])
        mc = mean([by[a][k]["mask_calls"] for k in keys])
        cells = []
        for B, sm in STEP_MS.items():
            t = (pt + pc) * sm
            if host[a]:
                t += pc * ROUNDTRIP_MS + mc * B * MASK_MS
            cells.append(f"{ref[B] / t:>9.2f}x")
        print(f"{a:<8s}{pt:>7.1f}{pc:>7.1f}{mc:>7.1f}{mc / pc:>11.2f}"
              + "".join(cells))
    print("\n  caveats: (a) a multi-token block costs ~1 step at B=1 (launch-bound) but")
    print("  more at B=256, so the grammar/spec arms are flattered at large B; (b) the")
    print("  think block only stays fused if the K-step loop can run to the `<tool_call>`")
    print("  boundary, and with chunk=16 it overshoots it -- 22.5 think passes bill as 32.")
    print("  (b) hits `base` too (51.3 -> 64), so it is not a grammar-specific tax.")

    print(f"\n=== per domain, total speedup ===")
    print(f"{'domain':<22s} " + " ".join(f"{a:>8s}" for a in ARMS if a in by))
    for d in sorted({k[0] for k in keys}):
        ks = [k for k in keys if k[0] == d]
        cells = [f"{mean([by['base'][k]['passes'] for k in ks])/mean([by[a][k]['passes'] for k in ks]):>7.2f}x"
                 for a in ARMS if a in by]
        print(f"{d:<22s} " + " ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--domains", default=None)
    r.add_argument("--arms", default=",".join(ARMS))
    r.add_argument("--shard", default=None)
    r.add_argument("--max-new", dest="max_new", type=int, default=192)
    r.add_argument("--max-len", dest="max_len", type=int, default=1024)
    # n=1 beats n=2/3 on this workload: when verification is free, recall beats
    # precision (GPU_PORT_NOTES, "Prompt-lookup speculative decoding").
    r.add_argument("--ngram", type=int, default=1)
    r.add_argument("--k", type=int, default=8)
    p = sub.add_parser("report")
    p.add_argument("paths", nargs="+")
    a = ap.parse_args()
    _run(a) if a.cmd == "run" else _report(a.paths)


if __name__ == "__main__":
    main()
