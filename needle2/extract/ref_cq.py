"""Reference CQ pack/unpack, lifted verbatim from upstream/v2 needle/model/{quantize,export}.py.

This is the *authoritative* codec — the code that produced the shipped blob — with
the jax dependency dropped (every function used here is numpy-only in the original).
Kept separate from `cq.py` so the reverse-engineered decoder can be diffed against it.
"""
import functools

import numpy as np

TERNARY_BITS = 1.58
TERNARY_RECORD_BITS = 5
_TERNARY_CB = np.array([-1.2240064, 0.0, 1.2240064])


def _lloyd_max_gaussian(bits, iters=200, samples=400000, seed=0):
    levels = 1 << bits
    x = np.sort(np.random.RandomState(seed).randn(samples))
    c = x[((np.arange(levels) + 0.5) / levels * samples).astype(int)].astype(np.float64)
    for _ in range(iters):
        bnd = (c[:-1] + c[1:]) / 2.0
        idx = np.searchsorted(bnd, x)
        for k in range(levels):
            m = idx == k
            if m.any():
                c[k] = x[m].mean()
    return np.sort(c)


@functools.lru_cache(maxsize=None)
def cq_codebook(bits, group_size):
    cb = _TERNARY_CB if bits == TERNARY_BITS else _lloyd_max_gaussian(bits)
    return (cb / np.sqrt(group_size)).astype(np.float32)


@functools.lru_cache(maxsize=None)
def cq_hadamard(group_size):
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < group_size:
        H = np.block([[H, H], [H, -H]])
    return (H / np.sqrt(group_size)).astype(np.float32)


def nearest_idx(x, cb):
    flat = x.reshape(-1)
    pos = np.clip(np.searchsorted(cb, flat), 1, len(cb) - 1)
    left, right = cb[pos - 1], cb[pos]
    idx = np.where(np.abs(flat - left) <= np.abs(flat - right), pos - 1, pos)
    return idx.reshape(x.shape).astype(np.uint8)


def pack_lsb(idx, bits):
    out, in_pad = idx.shape
    g = idx.reshape(out, in_pad // 8, 8).astype(np.uint64)
    word = np.zeros(g.shape[:-1], np.uint64)
    for i in range(8):
        word |= g[..., i] << (i * bits)
    packed = np.empty(word.shape + (bits,), np.uint8)
    for b in range(bits):
        packed[..., b] = (word >> (8 * b)) & 0xFF
    return packed.reshape(out, in_pad * bits // 8)


def unpack_lsb(packed, bits, in_pad):
    out = packed.shape[0]
    chunks = packed.reshape(out, in_pad // 8, bits).astype(np.uint64)
    word = np.zeros(chunks.shape[:-1], np.uint64)
    for b in range(bits):
        word |= chunks[..., b] << (8 * b)
    idx = np.empty((out, in_pad // 8, 8), np.uint8)
    mask = (1 << bits) - 1
    for i in range(8):
        idx[..., i] = (word >> (i * bits)) & mask
    return idx.reshape(out, in_pad)


def pack_ternary_crumbs(idx):
    crumbs = np.where(idx == 0, 3, idx - 1).astype(np.uint8)
    return pack_lsb(crumbs, 2)


def unpack_ternary_crumbs(packed, in_pad):
    crumbs = unpack_lsb(packed, 2, in_pad)
    return np.where(crumbs == 3, 0, crumbs + 1).astype(np.uint8)


def cq_pack(w, bits, group):
    """[out, in] float weights -> (packed uint8 [out, in_pad*bits/8], f16 norms [out, ngroups])."""
    cb = cq_codebook(bits, group)
    H = cq_hadamard(group)
    out, D = w.shape
    pad = (-D) % group
    wp = np.pad(w, ((0, 0), (0, pad))) if pad else w
    in_pad = wp.shape[1]
    g = wp.reshape(out, in_pad // group, group).astype(np.float32)
    rot = g @ H
    norm = np.sqrt((rot ** 2).sum(-1, keepdims=True))
    unit = rot / np.maximum(norm, 1e-12)
    idx = nearest_idx(unit, cb).reshape(out, in_pad)
    packed = pack_ternary_crumbs(idx) if bits == TERNARY_BITS else pack_lsb(idx, bits)
    return packed, norm[:, :, 0].astype(np.float16)


def cq_unpack(packed, norms, out, in_dim, bits, group):
    """The inverse. NOTE the trailing `@ H` -- the step the RE'd decoder was missing."""
    record_bits = bits
    if bits == TERNARY_RECORD_BITS:
        bits = TERNARY_BITS
    cb = cq_codebook(bits, group)
    H = cq_hadamard(group)
    in_pad = (in_dim + group - 1) // group * group
    if record_bits == TERNARY_RECORD_BITS:
        idx = unpack_ternary_crumbs(packed, in_pad)
    else:
        idx = unpack_lsb(packed, bits, in_pad)
    unit = cb[idx].reshape(out, in_pad // group, group)
    rot = unit * norms.reshape(out, in_pad // group, 1).astype(np.float32)
    w = (rot @ H).reshape(out, in_pad)
    return w[:, :in_dim]


def split_blob(raw, out, in_dim, bits, group):
    """Split a stored CQ payload into (packed, norms) using the documented layout."""
    in_pad = (in_dim + group - 1) // group * group
    ngroups = in_pad // group
    nb = out * in_pad * bits // 8
    a = np.frombuffer(raw, dtype=np.uint8)
    packed = a[:nb].reshape(out, in_pad * bits // 8)
    norms = a[nb:nb + out * ngroups * 2].view(np.float16).reshape(out, ngroups)
    return packed, norms


def decode_tensor(t, raw):
    """Reference-decode one cact Tensor object to float32 [out, in]."""
    shape = t.shape[: t.ndim]
    out = int(np.prod(shape[:-1])) if t.ndim > 1 else 1
    in_dim = int(shape[-1])
    packed, norms = split_blob(raw, out, in_dim, t.bits, t.group)
    w = cq_unpack(packed, norms, out, in_dim, t.bits, t.group)
    return w.reshape(shape)
