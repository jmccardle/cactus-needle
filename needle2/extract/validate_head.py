"""Structural validation of token_embd against the binary's own logits.

The LM head is tied to the embedding (no other [vocab, d_model] tensor exists),
so the binary's logit vector must lie in the column space of E = token_embd:

    logits = E @ h        (8192 equations, 512 unknowns)

Solving least squares for h and looking at the residual is a strong test: a
correctly decoded E fits to ~float noise, while a wrong codebook permutation
or bit order cannot fit 8192 equations with 512 free parameters.

Note this test is invariant to a global scale on E (it rescales h), so it
validates structure, not the sqrt(group_size) convention.
"""
import numpy as np
import cact, cq

LOGITS = "/tmp/needle_logits.f32"


def fit(E, y):
    h, *_ = np.linalg.lstsq(E, y, rcond=None)
    pred = E @ h
    resid = np.linalg.norm(y - pred) / np.linalg.norm(y)
    return resid, pred, h


def main():
    y = np.fromfile(LOGITS, dtype=np.float32).astype(np.float64)
    c = cact.load("needle2.cact")
    t = c.tensors[0]
    raw = np.frombuffer(c.raw(t), dtype=np.uint8)

    E = cq.decode(t, c.raw(t), c.codebook).astype(np.float64)
    print(f"E = token_embd {E.shape}, logits {y.shape}\n")

    variants = {}
    variants["recovered decode"] = E

    # --- controls: things that should NOT fit ---
    cb = cq.sub_codebook(c.codebook, t.bits)
    codes = cq.unpack_codes(raw, t.numel, t.bits)
    scales = raw[t.numel * t.bits // 8:].view(np.float16).astype(np.float32)[:t.numel // t.group]

    for r in (1, 8):
        v = cb[(codes.astype(np.int32) + r) % len(cb)].reshape(-1, t.group) * scales[:, None]
        variants[f"control: codebook rotated +{r}"] = v.reshape(E.shape).astype(np.float64)

    # MSB-first nibble order instead of LSB-first
    b = raw[: t.numel * t.bits // 8]
    swapped = ((b >> 4) | ((b & 0xF) << 4)).astype(np.uint8)
    c2 = cq.unpack_codes(swapped, t.numel, t.bits)
    v = cb[c2].reshape(-1, t.group) * scales[:, None]
    variants["control: MSB-first nibbles"] = v.reshape(E.shape).astype(np.float64)

    # scales shuffled across groups
    rng = np.random.default_rng(0)
    sh = scales.copy(); rng.shuffle(sh)
    v = cb[codes].reshape(-1, t.group) * sh[:, None]
    variants["control: scales shuffled"] = v.reshape(E.shape).astype(np.float64)

    variants["control: random gaussian"] = rng.normal(
        0, E.std(), size=E.shape)

    print(f"{'variant':<32} {'rel. residual':>14}   {'top-1 match':>11}")
    print("-" * 62)
    for name, M in variants.items():
        r, pred, h = fit(M, y)
        top_ok = int(np.argmax(pred)) == int(np.argmax(y))
        print(f"{name:<32} {r:>14.6f}   {str(top_ok):>11}")

    # detail for the real one
    r, pred, h = fit(E, y)
    order = np.argsort(-y)[:5]
    print(f"\nrecovered decode, top-5 logits:")
    print(f"  {'tok':>6} {'binary':>10} {'refit':>10}")
    for i in order:
        print(f"  {i:>6} {y[i]:>10.4f} {pred[i]:>10.4f}")
    print(f"\n  ||h|| = {np.linalg.norm(h):.4f}   max |err| = {np.abs(y-pred).max():.5f}")


if __name__ == "__main__":
    main()
