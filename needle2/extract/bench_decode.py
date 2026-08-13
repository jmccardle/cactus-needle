"""Simulate one autoregressive decode step and measure the unpacking penalty.

Per token the model streams every layer projection once (batch=1 matvec), so
this is the operation whose cost the packed/unpacked choice actually changes.

Three variants:
  A. f32 dense      -- weights pre-dequantised and resident (this export)
  B. f16 dense      -- half the bytes, upcast per matvec
  C. dequant-on-the-fly -- keep CQ packed, unpack each matrix per token (naive)

Reference: the real binary sustains ~515 tok/s on this machine.
"""
import time
import numpy as np
import cact, cq

REF_TOK_S = 515.0
L3_MB = 18.0


def timeit(fn, repeat=5):
    fn()
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    c = cact.load("needle2.cact")
    nl = c.config["num_layers"]

    # the per-layer projections touched once per token
    roles = ("q_proj", "k_proj", "v_proj", "gate", "out")
    idx = []
    for L in range(nl):
        base = 1 + L * 14
        idx += [base + 1, base + 2, base + 3, base + 6, base + 7]
    mats = [c.tensors[i] for i in idx]

    W32 = [cq.decode(t, c.raw(t), c.codebook) for t in mats]
    W16 = [w.astype(np.float16) for w in W32]
    raws = [np.frombuffer(c.raw(t), dtype=np.uint8) for t in mats]

    bytes32 = sum(w.nbytes for w in W32)
    bytes16 = sum(w.nbytes for w in W16)
    bytesq = sum(t.nbytes for t in mats)
    print(f"per-token weight working set ({len(mats)} matrices, {nl} layers)")
    print(f"  packed CQ  {bytesq/1e6:>8.2f} MB   {'(fits L3)' if bytesq/1e6 < L3_MB else '(exceeds L3)'}")
    print(f"  f16        {bytes16/1e6:>8.2f} MB   {'(fits L3)' if bytes16/1e6 < L3_MB else '(exceeds L3)'}")
    print(f"  f32        {bytes32/1e6:>8.2f} MB   {'(fits L3)' if bytes32/1e6 < L3_MB else '(exceeds L3)'}")
    print(f"  L3 on this box: {L3_MB} MB\n")

    xs32 = [np.ones(w.shape[1], dtype=np.float32) for w in W32]

    def step_f32():
        for w, x in zip(W32, xs32):
            w @ x

    def step_f16():
        for w, x in zip(W16, xs32):
            w.astype(np.float32) @ x

    def step_dequant():
        for t, raw, x in zip(mats, raws, xs32):
            cq.decode(t, raw.tobytes(), c.codebook) @ x

    print("=== one decode step (batch=1 matvec over all layer projections) ===")
    results = {}
    for name, fn in (("A. f32 dense (this export)", step_f32),
                     ("B. f16 dense", step_f16),
                     ("C. dequant-on-the-fly", step_dequant)):
        dt = timeit(fn, 5 if fn is not step_dequant else 2)
        results[name] = dt
        print(f"  {name:<28} {dt*1000:>8.2f} ms/token  -> {1/dt:>8.1f} tok/s")

    print(f"\n  reference: the binary itself      {1000/REF_TOK_S:>8.2f} ms/token  "
          f"-> {REF_TOK_S:>8.1f} tok/s  (packed CQ, AVX2, 12 threads)")

    best = min(results.values())
    print(f"\n  fastest unpacked variant is {REF_TOK_S/(1/best):.1f}x slower than the packed binary")

    # effective bandwidth achieved
    print("\n=== achieved bandwidth ===")
    for name, dt, nb in (("f32 dense", results["A. f32 dense (this export)"], bytes32),
                         ("f16 dense", results["B. f16 dense"], bytes16)):
        print(f"  {name:<12} {nb/dt/1e9:>6.1f} GB/s")
    print(f"  binary        {bytesq*REF_TOK_S/1e9:>6.1f} GB/s of packed weights "
          f"(L3-resident, so not DRAM-limited)")

    print("\n=== FLOP accounting (identical for all variants) ===")
    macs = sum(w.shape[0] * w.shape[1] for w in W32)
    print(f"  {macs/1e6:.1f}M MAC/token = {2*macs/1e6:.1f} MFLOP/token")
    print(f"  at {REF_TOK_S:.0f} tok/s -> {2*macs*REF_TOK_S/1e9:.1f} GFLOP/s")


if __name__ == "__main__":
    main()
