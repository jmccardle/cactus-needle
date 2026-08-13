"""Correctness gate item 4: batching must not change the tokens.

    ./needle2/extract/gpu.sh -m needle2.gpu.batch_invariance [--batches 1,8,64,256]
        [--kv-dtype bf16] [--allow-near-ties N]

Every throughput number the port publishes is a *batched* number, and until now nothing
checked that batching is exact. `golden.check` decodes one prompt at a time through
`Decoder.greedy`, so a bug that let row j read row 0's cache, or that made the result
depend on `batch`, would pass the gate and corrupt every served response.

Two arms, and the second is the one that matters:

  **homogeneous** -- the same prompt at every index of a batch of B. This is what the
  plan asks for, and it catches shape- and batch-size-dependent numerics (a reduction
  that changes order with B, an autotuned kernel selected per shape). It has a blind
  spot by construction: if row j read row 0's KV cache it would still produce the right
  answer, because row 0 holds the same prompt.

  **heterogeneous** -- distinct prompts at distinct indices. This closes that blind spot.
  It needs every row to share a prompt length, because `pos` is a scalar carried by the
  decode scan: rows are all at the same cache position by construction, and a right-
  padded short row would decode from a position its prompt never reached. The golden set
  happens to contain groups of exactly-equal-length prompts (four at 209 tokens, three at
  215, two each at 211 and 213), so the batch is filled by cycling one such group.

  **That length constraint is itself a finding, not an implementation detail of this
  file.** The driver cannot serve a batch of mixed-length prompts at all, which is a
  prerequisite for continuous batching -- see `useful_tokens.py` for why that matters.

Divergences are reported per row so a failure says *which* index broke, which separates
"batching is wrong" from "this prompt is a near-tie on this dtype".
"""
import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "extract"))

import jax
import jax.numpy as jnp

import run_forward
from needle2.gpu import golden as G
from needle2.gpu.driver import Decoder, EOS_ID, _next_bucket, peak_gpu_mb
from needle2.gpu.model import forward_scan

DTYPES = {"f32": jnp.float32, "bf16": jnp.bfloat16}


def _prefill_rows(d, id_rows):
    """`Decoder._prefill`, but each row carries its own prompt.

    The driver's own `_prefill` tiles one prompt across the batch, which is all the
    throughput benches need. Rows must be equal length -- see the module docstring.
    """
    batch, n = len(id_rows), len(id_rows[0])
    if any(len(r) != n for r in id_rows):
        raise ValueError("heterogeneous batch requires equal prompt lengths")
    pad_to = _next_bucket(n, d.pad_buckets)
    kc, vc = d._empty_cache(batch)
    ids = np.asarray(id_rows, np.int32)
    hist = np.zeros((batch, d.max_len), np.int32)
    hv = np.zeros((batch, d.max_len), bool)
    kvalid = np.zeros((batch, d.max_len), bool)
    hist[:, :n] = ids
    hv[:, :n] = True
    kvalid[:, :n] = True
    padded = np.zeros((batch, pad_to), np.int32)
    padded[:, :n] = ids
    logits, kc, vc = d.fwd(
        d.params, d.dcfg, jnp.asarray(padded), kc, vc, jnp.asarray(0, jnp.int32),
        d.cos, d.sin, jnp.asarray(kvalid),
        hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
    return logits, kc, vc, hist, hv, kvalid, n


def batched_greedy(d, id_rows, max_new):
    """Greedy decode every row of a batch, returning one token list per row.

    Unlike `Decoder._greedy_fused` this never exits early: EOS in one row must not
    shorten another, so all rows run the full `max_new` and are truncated on the host.
    That is exactly the issued-vs-useful waste `useful_tokens.py` quantifies.
    """
    logits, kc, vc, hist, hv, kvalid, n = _prefill_rows(d, id_rows)
    first = np.asarray(jnp.argmax(logits[:, n - 1], axis=-1))   # NOT [-1]: pads follow
    rows = [[int(t)] for t in first]

    dh, dv, dk = jnp.asarray(hist), jnp.asarray(hv), jnp.asarray(kvalid)
    tok = jnp.asarray(first, jnp.int32)[:, None]
    pos = jnp.asarray(n, jnp.int32)
    remaining = max_new - 1
    chunk = d.chunk or 1
    while remaining > 0:
        k = min(chunk, remaining)
        blk, tok, kc, vc, pos, dk, dh, dv = d._fused(k)(
            d.params, kc, vc, tok, pos, d.cos, d.sin, dk, dh, dv)
        b = np.asarray(blk)                                     # (k, B)
        for j, row in enumerate(rows):
            row.extend(int(t) for t in b[:, j])
        remaining -= k
    return [_trunc(r) for r in rows]


def _trunc(row):
    """Cut at the first EOS, inclusive -- `greedy` stops there, the scan cannot."""
    return row[:row.index(EOS_ID) + 1] if EOS_ID in row else row


def _top2gap(row):
    a = np.sort(np.asarray(row, np.float64))[-2:]
    return float((a[1] - a[0]) / max(abs(a[1]), 1e-9))


def trace_gaps(d, id_rows, max_new):
    """Top-2 logit gap for row 0 at every step, decoding one step at a time.

    Gate item 5: a divergence at a gap of ~0 is a near-tie that any change of reduction
    order may legitimately flip; a divergence at a wide gap is a bug. `batched_greedy`
    runs a fused scan and only returns tokens, so a failing case is re-run through the
    unfused path -- at the same batch, because the batch shape is the variable under test
    and re-tracing at B=1 would measure the wrong thing.

    The whole run is traced, not just the divergent step, because an absolute threshold
    is the wrong instrument: gaps in these generations have a median around 1-3, so
    "1.2e-02" reads as tiny or as large depending entirely on what the rest of the run
    looks like. The ratio to the run's own median is the scale-free statement.
    """
    logits, kc, vc, hist, hv, kvalid, n = _prefill_rows(d, id_rows)
    gaps = [_top2gap(logits[0, n - 1])]
    nxt = np.asarray(jnp.argmax(logits[:, n - 1], axis=-1), np.int32)[:, None]
    pos = n
    for _ in range(max_new - 1):
        hist[:, pos] = nxt[:, 0]
        hv[:, pos] = True
        kvalid[:, pos] = True
        logits, kc, vc = d.fwd(
            d.params, d.dcfg, jnp.asarray(nxt), kc, vc, jnp.asarray(pos, jnp.int32),
            d.cos, d.sin, jnp.asarray(kvalid),
            hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
        pos += 1
        gaps.append(_top2gap(logits[0, -1]))
        nxt = np.asarray(jnp.argmax(logits[:, -1], axis=-1), np.int32)[:, None]
        if int(nxt[0, 0]) == EOS_ID:
            break
    return gaps


def _groups(cases):
    """Prompt length -> case names, longest groups first."""
    by_len = defaultdict(list)
    for name, case in cases.items():
        by_len[len(case["prompt_ids"])].append(name)
    return sorted(by_len.items(), key=lambda kv: (-len(kv[1]), kv[0]))


def run(batches, max_len=512, kv_dtype=None, dtype=None, chunk=16, allow=0,
        pad=None, max_prompt=None, trunc=0):
    """Reference is B=1 *under the same decoder config*, so batch is the only variable.

    Comparing straight to the committed golden would confound two things: the golden was
    built at `PAD_BUCKET=256`, and changing the pad bucket changes the shapes XLA reduces
    over, which flips near-ties on its own (`golden.py` says so). B=1 is therefore
    re-decoded per configuration and also checked against the golden, so a config that
    has drifted from the gate is reported separately from a batching defect.
    """
    g = json.loads(G.golden_path().read_text())
    cases, max_new = dict(g["cases"]), g["max_new"]
    if max_prompt:
        cases = {n: c for n, c in cases.items()
                 if len(c["prompt_ids"]) <= max_prompt}
    params, config, _cfg, _tok = run_forward.load_all()
    pad = pad or G.PAD_BUCKET

    if trunc:
        # Synthetic equal-length prompts: a natural equal-length group exists only at
        # ~209 tokens, which needs the 256 bucket and so cannot be run at large batch
        # (see the prefill-logits note in main). Truncating distinct prompts to a common
        # length keeps the rows genuinely distinct, which is all the test requires.
        names = list(cases)[:16]
        het = [cases[n]["prompt_ids"][:trunc] for n in names]
        het_label = f"{len(names)} prompts truncated to {trunc} tokens (synthetic)"
    else:
        length, names = _groups(cases)[0]
        het = [cases[n]["prompt_ids"] for n in names]
        het_label = f"{len(names)} distinct prompts at {length} tokens: {', '.join(names)}"

    print(f"backend={jax.default_backend()} max_len={max_len} pad={pad} chunk={chunk} "
          f"weights={dtype or 'f32'} kv={kv_dtype or dtype or 'f32'}")
    print(f"cases: {len(cases)}  max_new={max_new}")
    print(f"heterogeneous: {het_label}\n")

    def _dec(batch):
        return Decoder(params, config, max_len=max_len, pad_buckets=(pad,),
                       forward=forward_scan, donate=True, chunk=chunk,
                       dtype=DTYPES[dtype] if dtype else jnp.float32,
                       kv_dtype=DTYPES[kv_dtype] if kv_dtype else None)

    # --- reference pass: B=1 under this exact config ---------------------------
    d1 = _dec(1)
    ref = {n: batched_greedy(d1, [c["prompt_ids"]], max_new)[0]
           for n, c in cases.items()}
    ref_het = [batched_greedy(d1, [r], max_new)[0] for r in het]
    drift = [n for n, c in cases.items() if ref[n] != c["tokens"]]
    print(f"B=1 vs committed golden: {len(cases) - len(drift)}/{len(cases)} exact"
          + (f"   (config drift on {', '.join(drift)})" if drift else ""))
    del d1

    bad = 0
    for batch in batches:
        if batch == 1:
            continue
        d = _dec(batch)
        homo_bad = []
        for name, case in cases.items():
            rows = batched_greedy(d, [case["prompt_ids"]] * batch, max_new)
            off = [j for j, r in enumerate(rows) if r != ref[name]]
            if off:
                homo_bad.append((name, off, rows[off[0]], ref[name]))

        pick = [j % len(het) for j in range(batch)]
        rows = batched_greedy(d, [het[j] for j in pick], max_new)
        het_bad = [(names[pick[j]], j) for j, r in enumerate(rows)
                   if r != ref_het[pick[j]]]

        hb, tb = len(homo_bad), len(het_bad)
        ok = (hb <= allow) and (tb <= allow)
        print(f"B={batch:<5} homogeneous {len(cases) - hb}/{len(cases)} cases match B=1 "
              f"| heterogeneous {batch - tb}/{batch} rows match B=1 "
              f"| peak {peak_gpu_mb():,.0f} MB   {'OK' if ok else 'FAIL'}")
        for name, off, got, want in homo_bad[:4]:
            i = next((j for j in range(min(len(got), len(want))) if got[j] != want[j]),
                     min(len(got), len(want)))
            gaps = trace_gaps(d, [cases[name]["prompt_ids"]] * batch, max_new)
            med = float(np.median(gaps))
            gap = gaps[i] if i < len(gaps) else float("nan")
            ratio = med / gap if gap else float("inf")
            kind = ("near-tie" if ratio > 50 else "NOT a tie -- investigate")
            print(f"    {name}: {len(off)}/{batch} rows differ, first index {off[0]}, "
                  f"step {i}: B=1 {want[i:i+1]} vs B={batch} {got[i:i+1]}")
            print(f"        top-2 gap {gap:.2e}, run median {med:.2f} "
                  f"({ratio:,.0f}x below median, rank {sorted(gaps).index(gap) + 1}"
                  f"/{len(gaps)}) -> {kind}")
        if het_bad:
            # Which rows fail is the whole diagnosis. If every failing row carries the
            # same *prompt*, the cause is that prompt (a near-tie), not its position in
            # the batch. Cross-row contamination would fail rows that share an index
            # pattern instead -- e.g. only high indices, or a contiguous block.
            per = defaultdict(list)
            for name, j in het_bad:
                per[name].append(j)
            carried = {n: sum(1 for j in range(batch) if names[pick[j]] == n)
                       for n in per}
            for name, idxs in per.items():
                whole = "ALL" if len(idxs) == carried[name] else f"{len(idxs)} of"
                print(f"    {name}: {whole} {carried[name]} rows carrying this prompt "
                      f"differ (indices {idxs[:4]}{'...' if len(idxs) > 4 else ''})")
            print(f"    -> {len(per)} of {len(het)} distinct prompts affected; "
                  f"failures track the prompt, not the row index"
                  if all(len(v) == carried[k] for k, v in per.items())
                  else "    -> failures do NOT track the prompt: investigate row indexing")
        bad += 0 if ok else 1
        del d
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,8,64,256")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--dtype", default=None, choices=sorted(DTYPES))
    ap.add_argument("--kv-dtype", default=None, choices=sorted(DTYPES))
    ap.add_argument("--allow-near-ties", type=int, default=0,
                    help="the declared bf16 relaxation; an f32 run needing it is a bug")
    # Large batch needs a small pad bucket. Prefill returns logits for every padded
    # position -- (B, pad, 32384) f32 is 8.5 GB at B=256/pad=256 and OOMs the card --
    # even though only row `n-1` is ever read. That is a real defect in the prefill
    # contract, recorded in GPU_PORT_NOTES.md; these flags are the workaround.
    ap.add_argument("--pad", type=int, default=None)
    ap.add_argument("--max-prompt", type=int, default=None,
                    help="only cases whose prompt is at most this many tokens")
    ap.add_argument("--trunc", type=int, default=0,
                    help="build the heterogeneous batch from prompts truncated to N tokens")
    a = ap.parse_args()
    raise SystemExit(run([int(x) for x in a.batches.split(",")], max_len=a.max_len,
                         kv_dtype=a.kv_dtype, dtype=a.dtype, chunk=a.chunk,
                         allow=a.allow_near_ties, pad=a.pad,
                         max_prompt=a.max_prompt, trunc=a.trunc))


if __name__ == "__main__":
    main()
