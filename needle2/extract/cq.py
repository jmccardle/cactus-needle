"""CQ (Cactus Quantization) decoder.

Payload layout (confirmed against the loader and empirically):
    [packed codes: numel*bits/8 bytes][per-group f16 scales: numel/group*2 bytes]

Packing is LSB-first within each byte, matching `cq4_unpack_group_avx2`:
    vpand(b,0xF) -> element 2i ; vpsrlw(b,4) -> element 2i+1

The codebook is a single 28-float table holding three sub-codebooks:
    [0:4]   2-bit    [4:12]  3-bit    [12:28] 4-bit
Each is the Lloyd-Max optimal quantiser for a unit Gaussian, pre-divided by
sqrt(group_size).

CQ quantises in a ROTATED basis: each group of `group_size` weights is first
multiplied by a normalised Walsh-Hadamard matrix H (H = Walsh/sqrt(group), so
H is orthogonal and symmetric), and it is the rotated vector that gets
unit-normalised and code-booked. Reconstruction is therefore

    w_group = (codebook[idx] * norm) @ H

and the trailing `@ H` is NOT optional -- omitting it leaves the weights in the
Hadamard domain, which is a different matrix. Verified bit-exact against the
reference writer by `verify_codec.py`.

The shipped runtime never materialises `@ H` on the weights: because H is
symmetric, (rot @ H) . x == rot . (H x), so it applies the (cheap, per-128)
fast Walsh-Hadamard transform to the *activation* instead and dots straight
against the packed codes. Anything exporting to a conventional dense matmul
(GGUF/ONNX/numpy/torch) must fold H into the weights, as `decode` does here.
"""
import functools

import numpy as np

SUBCODEBOOK = {2: (0, 4), 3: (4, 12), 4: (12, 28)}


@functools.lru_cache(maxsize=None)
def hadamard(group_size: int) -> np.ndarray:
    """Normalised Walsh-Hadamard matrix: orthogonal, symmetric, involutory."""
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < group_size:
        H = np.block([[H, H], [H, -H]])
    return (H / np.sqrt(group_size)).astype(np.float32)


def sub_codebook(codebook, bits):
    lo, hi = SUBCODEBOOK[bits]
    return np.asarray(codebook[lo:hi], dtype=np.float32)


def unpack_codes(raw: np.ndarray, numel: int, bits: int) -> np.ndarray:
    """Unpack LSB-first packed codes into a uint8 array of length numel."""
    nbytes = numel * bits // 8
    b = raw[:nbytes]
    per = 8 // bits
    shifts = np.arange(per, dtype=np.uint8) * bits
    mask = np.uint8((1 << bits) - 1)
    codes = (b[:, None] >> shifts[None, :]) & mask
    return codes.reshape(-1)[:numel]


def decode(tensor, raw: bytes, codebook) -> np.ndarray:
    """Dequantise one CQ tensor to float32 with its declared shape."""
    raw = np.frombuffer(raw, dtype=np.uint8)
    numel, bits, gs = tensor.numel, tensor.bits, tensor.group
    ngroups = numel // gs

    codes = unpack_codes(raw, numel, bits)
    scales = raw[numel * bits // 8:].view(np.float16).astype(np.float32)[:ngroups]

    cb = sub_codebook(codebook, bits)
    vals = cb[codes].reshape(ngroups, gs) * scales[:, None]
    vals = vals @ hadamard(gs)          # rotate back out of the Hadamard basis
    return vals.reshape(tensor.shape[: tensor.ndim])


def decode_f16(tensor, raw: bytes) -> np.ndarray:
    a = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    return a.reshape(tensor.shape[: tensor.ndim]) if tensor.ndim else a


def decode_any(tensor, raw: bytes, codebook):
    if tensor.dtype == 3:
        return decode(tensor, raw, codebook)
    if tensor.dtype == 1:
        return decode_f16(tensor, raw)
    if tensor.dtype == 2:
        a = np.frombuffer(raw, dtype=np.float32)
        return a.reshape(tensor.shape[: tensor.ndim]) if tensor.ndim else a
    return np.frombuffer(raw, dtype=np.uint8)


if __name__ == "__main__":
    import cact
    c = cact.load("needle2.cact")
    cb = c.codebook

    print("=== sub-codebook shape check (Lloyd-Max ratios) ===")
    for bits in (2, 3, 4):
        s = sub_codebook(cb, bits)
        print(f"  {bits}-bit ({len(s)} levels): {np.array2string(s, precision=4)}")
        print(f"        symmetric={np.allclose(s, -s[::-1], atol=1e-5)}  "
              f"rms*sqrt(128)={s.std()*np.sqrt(128):.4f}")

    print("\n=== norm-preservation test: sum(cb[c]^2) per group should be ~1 ===")
    for idx in (2, 0, 388, 385):
        t = c.tensors[idx]
        raw = np.frombuffer(c.raw(t), dtype=np.uint8)
        codes = unpack_codes(raw, t.numel, t.bits)
        cbs = sub_codebook(cb, t.bits)
        g = cbs[codes].reshape(-1, t.group)
        ss = (g ** 2).sum(axis=1)
        print(f"  #{idx:<4d} bits={t.bits} groups={g.shape[0]:>6d}  "
              f"sum(cb^2): mean={ss.mean():.4f} std={ss.std():.4f} "
              f"min={ss.min():.4f} max={ss.max():.4f}")

    print("\n=== decoded weight statistics ===")
    for idx in (0, 2, 3, 385, 388):
        t = c.tensors[idx]
        w = decode(t, c.raw(t), cb)
        print(f"  #{idx:<4d} {str(t.shape[:t.ndim]):>16s} bits={t.bits}  "
              f"std={w.std():.5f} absmax={np.abs(w).max():.5f} "
              f"1/sqrt(fan_in)={1/np.sqrt(t.shape[t.ndim-1]):.5f}")
