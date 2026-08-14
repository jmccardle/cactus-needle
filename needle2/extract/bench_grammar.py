"""Stage 0 instrument: grammar-constrained decoding on Needle 2 at n=200, two schema arms.

`bench_constrained.py` (loose, 1.26x) and `bench_constrained2.py` (tight, 1.99x) each ran
10 queries over 4 tools. That is too small to separate "the schema is the lever" from
noise, and it is the number the GPU integration plan is being sized against. This runs the
Needle-1 POC's 200 examples over 10 domains, with loose and tight as columns of one table.

Arms (identical prompt in all three -- only the grammar differs, see `tools_spec2`):

    stock   greedy argmax, no grammar
    loose   types and descriptions only, nothing required
    tight   patterns, enums, bounds, required-only

Cost axis is `passes` (model forward calls), not wall-clock: this is the unjitted CPU
reference path, where absolute ms is ~50x off the jitted path and meaningless
(REVERSE_ENGINEERING_REPORT §11.3). `passes` is what transfers to the GPU driver -- and
what it transfers *to* is the open question this run is sizing, because the fused K-step
loop cannot host-mask per token (`gpu/driver.py:_fused`).

Usage:
    python bench_grammar.py run --out rows.jsonl                  # all 200, all arms
    python bench_grammar.py run --shard 0/6 --out rows.0.jsonl    # one shard of six
    python bench_grammar.py report rows.*.jsonl                   # aggregate table
"""
import argparse
import glob
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

# `needle2.gpu.model` is imported for the scan forward; this file lives two levels down.
_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

ARMS = ("stock", "loose", "tight")


def _jit_runner(bc, nd, jax, jnp, max_len):
    """`bench_constrained.Runner` with the forward jitted and `max_len` pinned.

    The recorded rounds ran the reference forward eagerly, which was affordable at a
    199-token prompt (4 tools). This harness shows all 10 tools on every query -- a
    719-token prompt -- and 600 eager generations do not finish in a useful time.

    Three changes, none of which touches the decode *algorithm*:

      - jit the forward. The decode loop stays on the host, so per-step logit masking
        still interposes exactly as before; only the forward is compiled.
      - use `gpu/model.py:forward_scan` rather than the reference `_forward_cached`.
        The reference unrolls all 27 layers in Python, and jitting that at max_len 960
        builds a module large enough that LLVM fails to compile it outright ("Cannot
        allocate memory", ~200 times, then the process dies). `forward_scan` is the
        same arithmetic with `lax.scan` over layers -- it is the port's shipped forward
        and is gated token-exact against the reference by `gpu/golden.py`. `--eager`
        keeps the original path, and `--verify` checks the two agree token-for-token.
      - pin `max_len` for every query instead of sizing it per prompt, so the cache
        shapes are constant and the compile is reused across all 200 examples. Varying
        `S` (1 for a normal step, `len(ff)` for an injected run) still compiles per
        distinct value, but there are few of those and they amortise.
    """
    from needle2.gpu.model import forward_scan

    class JitRunner(bc.Runner):
        def __init__(self):
            super().__init__()
            self.max_len = max_len
            self.cos, self.sin = nd.precompute_rope_freqs(
                self.config.d_model // self.config.num_heads, max_len,
                self.config.rope_theta)
            dcfg = self.dcfg

            @jax.jit
            def fwd(params, toks, kc, vc, pos, cos, sin, hist, hv):
                # `hv` serves as both history validity (Engram) and KV validity: the
                # decode loop writes a slot before feeding it, so the two coincide,
                # which is also how `driver.py` carries them.
                return forward_scan(params, dcfg, toks, kc, vc, pos, cos, sin,
                                    key_valid=hv, hist=hist, hist_valid=hv)
            self._jfwd = fwd

        def _prep(self, prompt, max_new):
            ids = self.tok.encode(prompt)
            n = len(ids)
            if n + max_new + 1 > self.max_len:
                raise ValueError(f"prompt {n} + {max_new} exceeds max_len {self.max_len}")
            kc, vc = nd.init_kv_cache(self.config, 1, self.max_len)
            hist = np.zeros((1, self.max_len), np.int32)
            hist[0, :n] = ids
            hv = np.zeros((1, self.max_len), bool)
            hv[0, :n] = True
            return ids, n, self.max_len, self.cos, self.sin, kc, vc, hist, hv

        def _fwd(self, toks, kc, vc, pos, cos, sin, hist, hv):
            return self._jfwd(self.params, jnp.asarray([toks], jnp.int32), kc, vc,
                              jnp.asarray(pos, jnp.int32), cos, sin,
                              jnp.asarray(hist), jnp.asarray(hv))

    return JitRunner()


def _run(args):
    import bench_constrained as bc            # imports v2ref: puts upstream/v2 on sys.path
    import needle2_llg
    import run_forward
    import tools_spec2 as ts

    import jax
    import jax.numpy as jnp
    from needle.model import decode as nd     # must follow the bench_constrained import

    ex = ts.load_examples(limit=args.limit,
                          domains=args.domains.split(",") if args.domains else None)
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        ex = [e for j, e in enumerate(ex) if j % n == i]

    r = (bc.Runner() if args.eager
         else _jit_runner(bc, nd, jax, jnp, args.max_len))
    tools_json = ts.tools_json()
    arms = {"stock": None}
    if "loose" in args.arms:
        arms["loose"] = needle2_llg.Needle2LLG(r.tok, r.V, ts.schemas_loose())
    if "tight" in args.arms:
        arms["tight"] = needle2_llg.Needle2LLG(r.tok, r.V, ts.schemas_tight())
    arms = {k: v for k, v in arms.items() if k in args.arms}

    out = open(args.out, "w", buffering=1)
    t_start = time.perf_counter()
    for idx, (domain, query, expected) in enumerate(ex):
        prompt = run_forward.chat_prompt(f"<tools>{tools_json}</tools>\n{query}")
        for arm, llg in arms.items():
            t0 = time.perf_counter()
            ids, passes, _ = r.generate(prompt, llg, max_new=args.max_new)
            dt = time.perf_counter() - t0
            text = r.tok.decode([t for t in ids if t != needle2_llg.EOS_ID])
            call = bc.parse_call(text)
            sc = ts.score_call(domain, call)
            # Needle 2 emits a <think> block before <tool_call>, and the grammar only
            # applies between <tool_call> and </tool_call>. Everything before the start
            # token is invisible to jump-ahead, so it is a floor on the pass count no
            # schema can lower -- record it rather than let it hide inside `passes`.
            pre = (ids.index(needle2_llg.TOOL_CALL_START_ID)
                   if needle2_llg.TOOL_CALL_START_ID in ids else None)
            out.write(json.dumps({
                "domain": domain, "query": query, "arm": arm,
                "passes": passes, "sec": round(dt, 3),
                "tokens": len(ids), "pre_call_tokens": pre,
                "truncated": len(ids) >= args.max_new,
                "call": call, "text": text[:400],
                "json_ok": sc["json_ok"], "name_ok": sc["name_ok"],
                "keys_ok": sc["keys_ok"], "values_ok": sc["values_ok"],
                "exact": ts.exact_match(domain, call, expected),
            }) + "\n")
        el = time.perf_counter() - t_start
        print(f"[{args.shard or '0/1'}] {idx+1}/{len(ex)} {domain:<22s} "
              f"{el:6.0f}s elapsed, {el/(idx+1)*(len(ex)-idx-1):6.0f}s left", flush=True)
    out.close()


def _pct(rows, key):
    return 100.0 * sum(bool(r[key]) for r in rows) / max(len(rows), 1)


def _report(paths):
    rows = []
    for p in paths:
        for pat in glob.glob(p):
            rows.extend(json.loads(l) for l in open(pat) if l.strip())
    if not rows:
        sys.exit("no rows")
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    by_arm = {a: v for a, v in by_arm.items() if v}
    n = len(by_arm[next(iter(by_arm))])
    base = np.mean([r["passes"] for r in by_arm["stock"]]) if "stock" in by_arm else None

    def line(label, rs):
        p = np.mean([r["passes"] for r in rs])
        sp = f"{base/p:.2f}x" if base else "-"
        pre = [r["pre_call_tokens"] for r in rs if r.get("pre_call_tokens") is not None]
        trunc = sum(bool(r.get("truncated")) for r in rs)
        return (f"{label:<8s} {_pct(rs,'json_ok'):6.0f} {_pct(rs,'name_ok'):6.0f} "
                f"{_pct(rs,'values_ok'):8.0f} {_pct(rs,'exact'):6.0f} "
                f"{p:8.1f} {sp:>8s} {np.mean(pre) if pre else float('nan'):9.1f} "
                f"{trunc:>6d}  {len(rs):>5d}")

    print(f"\n=== overall (n={n} per arm) ===")
    print(f"{'arm':<8s} {'json%':>6s} {'name%':>6s} {'valid%':>8s} {'exact%':>6s} "
          f"{'passes':>8s} {'speedup':>8s} {'pre-call':>9s} {'trunc':>6s}  {'rows':>5s}")
    print("-" * 84)
    for a in ARMS:
        if a in by_arm:
            print(line(a, by_arm[a]))

    # What the grammar can and cannot reach. `pre-call` tokens are emitted before
    # <tool_call> and are never masked, so they bound the achievable speedup: even a
    # grammar that collapsed the entire tool call to one pass would still pay them.
    if "stock" in by_arm and "tight" in by_arm:
        s_pre = [r["pre_call_tokens"] for r in by_arm["stock"]
                 if r.get("pre_call_tokens") is not None]
        if s_pre:
            pre = float(np.mean(s_pre))
            print(f"\nstock: {base:.1f} passes, of which {pre:.1f} precede <tool_call> "
                  f"({100*pre/base:.0f}% grammar-invisible)")
            print(f"ceiling if the tool call collapsed to a single pass: "
                  f"{base/(pre+1):.2f}x  (measured tight: {base/np.mean([r['passes'] for r in by_arm['tight']]):.2f}x)")

    print(f"\n=== per domain: valid% / passes ===")
    doms = sorted({r["domain"] for r in rows})
    have = [a for a in ARMS if a in by_arm]
    print(f"{'domain':<22s} " + " ".join(f"{a:>16s}" for a in have) + f" {'tight sp':>9s}")
    print("-" * (23 + 17 * len(have) + 10))
    for d in doms:
        cells, pv = [], {}
        for a in have:
            rs = [r for r in by_arm[a] if r["domain"] == d]
            pv[a] = np.mean([r["passes"] for r in rs]) if rs else float("nan")
            cells.append(f"{_pct(rs,'values_ok'):8.0f}%{pv[a]:7.1f}")
        sp = (f"{pv['stock']/pv['tight']:.2f}x"
              if "stock" in pv and "tight" in pv and pv["tight"] else "-")
        print(f"{d:<22s} " + " ".join(cells) + f" {sp:>9s}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=None, help="examples per domain")
    r.add_argument("--domains", default=None)
    r.add_argument("--arms", default="stock,loose,tight")
    r.add_argument("--shard", default=None, help="i/n")
    # 96 (the recorded rounds' budget) truncates mid-tool-call here: the <think> block
    # alone is ~57 tokens on these queries, where the 4-tool capital questions it was
    # tuned on barely thought at all.
    r.add_argument("--max-new", dest="max_new", type=int, default=192)
    # 10-tool prompt is ~719 tokens + the query + max_new, pinned so the compile is
    # shared across all 200 examples rather than recompiled per prompt length.
    r.add_argument("--max-len", dest="max_len", type=int, default=1024)
    r.add_argument("--eager", action="store_true",
                   help="unjitted reference forward, as the recorded rounds ran")
    p = sub.add_parser("report")
    p.add_argument("paths", nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        _run(a)
    else:
        _report(a.paths)


if __name__ == "__main__":
    main()
