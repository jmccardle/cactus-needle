"""Settle the CQ codec against upstream/v2's reference writer.

Three checks, in increasing strength:

  1. codebook identity  -- the 28 f32 in the shipped header vs the analytic
     Lloyd-Max/sqrt(group) table the writer emits. Confirms the header is the
     same object the reference code builds.
  2. bit-exact round-trip -- reference-decode the shipped bytes, then
     reference-RE-encode them. Quantisation is idempotent on already-quantised
     values, so if the blob was produced by this codec the packed indices and
     f16 norms must come back bit-identical. This is the decisive oracle: it
     needs no forward pass and no runtime.
  3. delta vs the RE'd decoder -- confirms the *only* discrepancy is the
     missing Walsh-Hadamard rotation, i.e. cq.decode(t) @ H == reference.
"""
import sys

import numpy as np

import cact
import cq
import ref_cq

BLOB = sys.argv[1] if len(sys.argv) > 1 else "../needle"


def load_blob(path):
    """The container is linked into the executable; find its magic and slice from there."""
    import struct
    b = open(path, "rb").read()
    off = b.find(struct.pack("<I", cact.MAGIC))
    if off < 0:
        raise SystemExit(f"no cact magic in {path}")
    print(f"[blob] {path}: container at file offset 0x{off:x}\n")
    return b[off:]


def main():
    c = cact.load(load_blob(BLOB))
    stored = np.asarray(c.codebook, dtype=np.float32)

    print("=== 1. codebook identity (shipped header vs reference writer) ===")
    ok_all = True
    for bits, (lo, hi) in cq.SUBCODEBOOK.items():
        ref = ref_cq.cq_codebook(bits, 128)
        got = stored[lo:hi]
        d = np.abs(ref - got).max()
        ok = d < 1e-6
        ok_all &= ok
        print(f"  {bits}-bit  max|shipped - lloyd_max/sqrt(128)| = {d:.3e}   {'MATCH' if ok else 'DIFFER'}")
    print(f"  -> the stored codebook already carries the 1/sqrt(group) factor\n")

    cqt = [t for t in c.tensors if t.dtype == 3]
    print(f"=== 2. bit-exact round-trip over all {len(cqt)} CQ tensors ===")
    print(f"  {'tensor':>8s} {'shape':>16s} {'bits':>5s} {'idx bit-exact':>14s} {'norms bit-exact':>16s}")
    bad = []
    for t in cqt:
        shape = t.shape[: t.ndim]
        out = int(np.prod(shape[:-1])) if t.ndim > 1 else 1
        in_dim = int(shape[-1])
        raw = c.raw(t)
        packed0, norms0 = ref_cq.split_blob(raw, out, in_dim, t.bits, t.group)
        w = ref_cq.cq_unpack(packed0, norms0, out, in_dim, t.bits, t.group)
        packed1, norms1 = ref_cq.cq_pack(w, t.bits, t.group)
        pe = np.array_equal(packed0, packed1)
        ne = np.array_equal(norms0.view(np.uint16), norms1.view(np.uint16))
        if not (pe and ne):
            bad.append((t.index, pe, ne))
        if t.index in (0, 2, 3, 4, 385) or not (pe and ne):
            print(f"  #{t.index:<7d} {str(shape):>16s} {t.bits:>5d} "
                  f"{str(pe):>14s} {str(ne):>16s}")
    print(f"  ... {len(cqt) - len(bad)}/{len(cqt)} tensors round-trip bit-exactly")
    if bad:
        print(f"  MISMATCHES: {bad[:10]}")
    print()

    print("=== 3. delta between the RE'd decoder and the reference ===")
    H = ref_cq.cq_hadamard(128)
    for idx in (0, 2, 3, 385):
        t = c.tensors[idx]
        shape = t.shape[: t.ndim]
        mine = cq.decode(t, c.raw(t), c.codebook).astype(np.float32)
        ref = ref_cq.decode_tensor(t, c.raw(t))
        rel = np.abs(mine - ref).max() / (np.abs(ref).max() + 1e-30)
        # apply the missing rotation to the RE'd output and re-compare
        m2 = (mine.reshape(-1, shape[-1] // 128, 128) @ H).reshape(shape)
        rel2 = np.abs(m2 - ref).max() / (np.abs(ref).max() + 1e-30)
        print(f"  #{idx:<4d} {str(shape):>16s}  as-extracted rel-err {rel:8.3e}   "
              f"after @H {rel2:8.3e}")

    print("\n=== decoded weight statistics (reference decode) ===")
    for idx in (0, 2, 3, 385):
        t = c.tensors[idx]
        w = ref_cq.decode_tensor(t, c.raw(t))
        fan_in = t.shape[t.ndim - 1]
        print(f"  #{idx:<4d} {str(t.shape[:t.ndim]):>16s} bits={t.bits}  std={w.std():.5f}  "
              f"absmax={np.abs(w).max():.5f}  1/sqrt(fan_in)={1/np.sqrt(fan_in):.5f}")

    return 0 if (ok_all and not bad) else 1


if __name__ == "__main__":
    sys.exit(main())
