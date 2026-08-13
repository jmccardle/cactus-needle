"""Is the CPU-vs-GPU golden divergence a near-tie or a bug?

Prints the top-2 logit gap at and around the divergence step. A gap near zero means the
two backends' reduction orders picked different sides of a coin-flip, which is expected
and benign. A wide gap means something is actually wrong.

    ./needle2/extract/gpu.sh -m needle2.gpu.diag_divergence plain01 24
    JAX_PLATFORMS=cpu python -m needle2.gpu.diag_divergence plain01 24
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "extract"))

import jax

from needle2.gpu.golden import GOLDEN_PATH, _decoder

CASE = sys.argv[1] if len(sys.argv) > 1 else "plain01"
STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 24
ARM = sys.argv[3] if len(sys.argv) > 3 else "reference"


def main():
    g = json.loads(GOLDEN_PATH.read_text())
    case = g["cases"][CASE]
    dec, tok, _ = _decoder(arm=ARM)
    got, gaps = dec.greedy_trace(case["prompt_ids"], g["max_new"])
    want = case["tokens"]

    print(f"backend {jax.default_backend()}  arm={ARM}  case={CASE}\n")
    lo, hi = max(0, STEP - 3), min(len(gaps), STEP + 4)
    print(f"{'step':>5s} {'golden':>7s} {'got':>7s} {'top2 gap (rel)':>16s}  note")
    for i in range(lo, hi):
        w = want[i] if i < len(want) else None
        t = got[i] if i < len(got) else None
        mark = "" if w == t else "  <-- DIVERGES"
        print(f"{i:>5d} {str(w):>7s} {str(t):>7s} {gaps[i]:>16.3e}{mark}")

    if STEP < len(gaps):
        print(f"\ntop-2 relative gap at step {STEP}: {gaps[STEP]:.3e}")
        print("near-tie (<1e-2)" if gaps[STEP] < 1e-2 else "NOT a near-tie -- investigate")
    print(f"\nmin gap over all steps: {min(gaps):.3e} at step {gaps.index(min(gaps))}")


if __name__ == "__main__":
    main()
