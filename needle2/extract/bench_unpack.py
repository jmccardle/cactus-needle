"""Cost of unpacking CQ -> float32.

Two separate penalties matter and they are often confused:

  1. one-time unpack cost   -- paid once at load, amortised over a session
  2. resident/bandwidth cost -- paid on *every* token, because autoregressive
     decode is memory-bound: each token streams the entire weight set once,
     so weight bytes/token is the thing that caps tokens/s
"""
import time, sys
import numpy as np
import cact, cq


def timeit(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    c = cact.load("needle2.cact")
    cqt = [t for t in c.tensors if t.dtype == 3]
    f16t = [t for t in c.tensors if t.dtype == 1]

    packed = sum(t.nbytes for t in c.tensors)
    unpacked = sum(t.numel * 4 for t in c.tensors if t.dtype in (1, 3))
    cq_packed = sum(t.nbytes for t in cqt)
    cq_unpacked = sum(t.numel * 4 for t in cqt)

    print("=== footprint ===")
    print(f"  packed blob            {packed/1e6:>9.2f} MB")
    print(f"  dequantised to f32     {unpacked/1e6:>9.2f} MB   ({unpacked/packed:.2f}x)")
    print(f"    of which CQ tensors  {cq_packed/1e6:>9.2f} MB -> {cq_unpacked/1e6:.2f} MB "
          f"({cq_unpacked/cq_packed:.2f}x)")
    print(f"  as f16                 {unpacked/2/1e6:>9.2f} MB   ({unpacked/2/packed:.2f}x)")

    print("\n=== one-time unpack cost (numpy, single core) ===")
    def unpack_all():
        for t in cqt:
            cq.decode(t, c.raw(t), c.codebook)
    dt = timeit(unpack_all, 3)
    print(f"  {len(cqt)} CQ tensors -> f32 : {dt*1000:>8.1f} ms "
          f"({cq_unpacked/1e6/dt:.0f} MB/s output)")

    # breakdown: where does the time actually go?
    t = max(cqt, key=lambda x: x.numel)
    raw = np.frombuffer(c.raw(t), dtype=np.uint8)
    n, bits, gs = t.numel, t.bits, t.group
    cb = cq.sub_codebook(c.codebook, bits)
    codes_t = timeit(lambda: cq.unpack_codes(raw, n, bits))
    codes = cq.unpack_codes(raw, n, bits)
    gather_t = timeit(lambda: cb[codes])
    scales = raw[n*bits//8:].view(np.float16).astype(np.float32)[:n//gs]
    vals = cb[codes].reshape(-1, gs)
    scale_t = timeit(lambda: vals * scales[:, None])
    print(f"\n  largest tensor #{t.index} {tuple(t.shape[:t.ndim])} {bits}-bit, "
          f"{n/1e6:.2f}M values:")
    print(f"    bit unpack   {codes_t*1000:>7.1f} ms")
    print(f"    codebook gather {gather_t*1000:>4.1f} ms")
    print(f"    scale mul    {scale_t*1000:>7.1f} ms")

    print("\n=== per-token bandwidth at decode (batch=1) ===")
    print("  decode is memory-bound: one full pass over the weights per token")
    for label, nbytes in (("packed CQ (what the binary does)", packed),
                          ("f16", unpacked // 2),
                          ("f32 (this export)", unpacked)):
        print(f"    {label:<34} {nbytes/1e6:>8.2f} MB/token")
    print(f"\n  ratio f32 / packed = {unpacked/packed:.2f}x more bytes moved per token")

    # what that implies against real bandwidth
    print("\n  implied ceiling at a few bandwidths (pure weight streaming):")
    print(f"    {'':22} {'packed':>12} {'f16':>12} {'f32':>12}")
    for name, bw in (("DDR4-3200 dual (~40GB/s)", 40e9),
                     ("DDR5 dual (~80GB/s)", 80e9),
                     ("RTX 4090 (~1008GB/s)", 1008e9)):
        vals3 = [bw/packed, bw/(unpacked/2), bw/unpacked]
        print(f"    {name:<22} " + "".join(f"{v:>11.0f}/s" for v in vals3))


if __name__ == "__main__":
    main()
