"""How much of the issued throughput is useful? -- the measurement Stage 7 was gated on.

    ./needle2/extract/gpu.sh -m needle2.gpu.useful_tokens [--max-new 96] [--trials 4000]

(No GPU needed -- it reads the committed golden set. `gpu.sh` is just the interpreter.)

Every decode figure the port has published is *issued* tok/s: `batch / step_ms`, where
every stream runs every step because `lax.scan` has a fixed length and cannot break on
EOS. The plan makes Stage 7 conditional on this gap being large, and the gap was never
measured -- so the condition was never evaluated and the caveat sat on every table
without a number attached to it.

The golden set already contains the answer. It is 24 greedy generations at `max_new=96`,
each truncated where the model actually emitted EOS, so the generation-length
distribution is right there and is the *model's* distribution on this workload, not a
guess. Split by kind, because the two halves behave completely differently and the
tool-call half is the workload the port exists for.

Three serving policies are priced against that distribution:

  **fixed scan** -- what ships today. Every row runs `max_new` steps. Useful fraction is
  `E[len] / max_new`, independent of batch size.

  **batch-level early exit** -- stop the whole batch when its last row emits EOS. Useful
  fraction is `E[len] / E[max of B draws]`, which *degrades as B grows*: one long row
  holds the batch open. This is the cheap fix, and the numbers below are the argument
  against bothering with it.

  **continuous batching** -- retire a finished row and admit a new prompt in its slot.
  Useful fraction approaches 1 regardless of B. It is the only policy that closes the
  gap, and it needs something the driver cannot currently do: a batch whose rows sit at
  different cache positions (see `batch_invariance.py`, which can only build a
  heterogeneous batch out of prompts that happen to share a length).

E[max of B] is estimated by resampling the empirical lengths with replacement, which is
the honest thing to do with 12 samples per class -- no distributional assumption, and the
seed is fixed so the table is reproducible.
"""
import argparse
import json
import pathlib

import numpy as np

from needle2.gpu import golden as G


def _lengths(cases):
    tool = [len(c["tokens"]) for n, c in cases.items() if n.startswith("tool")]
    plain = [len(c["tokens"]) for n, c in cases.items() if n.startswith("plain")]
    return {"tool-call": tool, "plain chat": plain, "all": tool + plain}


def _expected_max(lengths, batch, trials, rng):
    """E[max of `batch` draws with replacement] from the empirical distribution."""
    if batch == 1:
        return float(np.mean(lengths))
    draws = rng.choice(lengths, size=(trials, batch), replace=True)
    return float(np.mean(draws.max(axis=1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=None, help="default: the golden set's")
    ap.add_argument("--batches", default="1,8,32,64,128,256,512")
    ap.add_argument("--trials", type=int, default=4000)
    ap.add_argument("--issued", type=float, default=53105.0,
                    help="measured issued aggregate tok/s to correct (bench_serving B=256)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    g = json.loads(G.golden_path(backend="gpu").read_text())
    cases = g["cases"]
    max_new = a.max_new or g["max_new"]
    batches = [int(x) for x in a.batches.split(",")]
    by_kind = _lengths(cases)
    rng = np.random.default_rng(0)

    print(f"golden set: {len(cases)} generations, max_new={max_new}\n")
    print(f"{'workload':<12}{'n':>4}{'mean':>8}{'median':>8}{'min':>6}{'max':>6}"
          f"{'hit EOS':>9}{'useful @ fixed scan':>21}")
    print("-" * 74)
    for kind, L in by_kind.items():
        eos = sum(1 for x in L if x < max_new)
        print(f"{kind:<12}{len(L):>4}{np.mean(L):>8.1f}{np.median(L):>8.1f}"
              f"{min(L):>6}{max(L):>6}{eos:>6}/{len(L):<3}"
              f"{np.mean(L) / max_new:>20.1%}")

    rows = []
    print(f"\nbatch-level early exit -- useful fraction by batch size "
          f"(E[len] / E[max of B]):")
    print(f"{'workload':<12}" + "".join(f"{'B=' + str(b):>9}" for b in batches))
    print("-" * (12 + 9 * len(batches)))
    for kind, L in by_kind.items():
        cells = []
        for b in batches:
            frac = float(np.mean(L)) / _expected_max(L, b, a.trials, rng)
            cells.append(frac)
            rows.append({"workload": kind, "batch": b, "policy": "batch_exit",
                         "useful_fraction": frac})
        print(f"{kind:<12}" + "".join(f"{c:>8.1%} " for c in cells))

    tool, allk = by_kind["tool-call"], by_kind["all"]
    print(f"\nWhat this does to the headline. Measured issued aggregate: "
          f"{a.issued:,.0f} tok/s.")
    for kind in ("tool-call", "all"):
        L = by_kind[kind]
        fixed = a.issued * np.mean(L) / max_new
        exit256 = a.issued * np.mean(L) / _expected_max(L, 256, a.trials, rng)
        print(f"  {kind:<10} fixed scan {fixed:>9,.0f} tok/s useful   |   "
              f"batch-exit @B=256 {exit256:>9,.0f}   |   continuous ~{a.issued:,.0f}")

    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
