#!/usr/bin/env python3
"""Export a Needle 2 `.cact` model to .npz (float32) + tokenizer/config JSON.

    python3 export.py ../needle -o needle2_export

Produces:
    <out>.npz             every tensor, dequantised, under its canonical name
    <out>_tokenizer.json  8192 pieces with scores/types and the special ids
    <out>_config.json     the model hyper-parameters from the container header

Names come from `canon_layout`, which transcribes the writer's own tensor loop
(upstream/v2 `export.py::_tensors`), so they are the producer's names.

CQ scale convention
-------------------
Settled: there is no correction to apply. The 28-float codebook stored in the
container header is already `lloyd_max / sqrt(group_size)` -- it matches the
writer's `_cq_codebook_np(bits, 128)` to 0.0e+00 for all three widths. The
earlier `--sqrt-correction` flag was based on a misreading of `cq_decode_row`
(which is not a dequantiser at all, see the report's 6.2) and has been removed;
applying it would have scaled every CQ tensor by an extra 1/11.31.

What *is* required, and was missing before, is the Walsh-Hadamard rotation:
CQ quantises in a rotated basis, so reconstruction is
`(codebook[idx] * norm) @ H`. `cq.decode` applies it. Verified bit-exact
against the reference codec by `verify_codec.py`.
"""
import argparse
import json
import struct
import sys

import numpy as np

import cact
import canon_layout as cl
import cq
import tokenizer as tokmod


def load_blob(path):
    """Accept either a bare .cact file or the executable it is linked into."""
    b = open(path, "rb").read()
    if len(b) >= 4 and struct.unpack_from("<I", b, 0)[0] == cact.MAGIC:
        return b
    off = b.find(struct.pack("<I", cact.MAGIC))
    if off < 0:
        raise SystemExit(f"no .cact container found in {path}")
    print(f"container found at file offset 0x{off:x}", file=sys.stderr)
    return b[off:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="../needle")
    ap.add_argument("-o", "--out", default="needle2_export")
    ap.add_argument("--f16", action="store_true", help="store as float16 (half the file)")
    a = ap.parse_args()

    c = cact.load(load_blob(a.path))
    cfg = c.config
    through = 1 + cfg["num_layers"] * 14 + 6 + 3 + cfg["num_engram_sites"] * 4 + 1
    H = cl.head_count(cfg["num_tensors"], through)
    names = cl.canon_names(cfg, H)

    arrays = {}
    tok_blob = None
    for i, name, _dt, _sh in names:
        t = c.tensors[i]
        if t.dtype == 4:
            tok_blob = c.raw(t)
            continue
        w = cq.decode_any(t, c.raw(t), c.codebook)
        arrays[name] = w.astype(np.float16) if a.f16 else np.asarray(w, np.float32)

    np.savez(a.out + ".npz", **arrays)
    nbytes = sum(v.nbytes for v in arrays.values())
    print(f"{len(arrays)} tensors -> {a.out}.npz  "
          f"({nbytes/1e6:.1f} MB {'f16' if a.f16 else 'f32'})")

    if tok_blob is not None:
        tk = tokmod.parse(tok_blob)
        meta = {
            "vocab_size": tk.vocab_size, "pad_id": tk.pad_id, "eos_id": tk.eos_id,
            "bos_id": tk.bos_id, "unk_id": tk.unk_id, "flags": tk.flags,
            "pieces": [t.text() for t in tk.tokens],
            "scores": [t.score for t in tk.tokens],
            "types": [t.type for t in tk.tokens],
        }
        json.dump(meta, open(a.out + "_tokenizer.json", "w"))
        print(f"{len(tk.tokens)} tokenizer pieces -> {a.out}_tokenizer.json")

    out_cfg = dict(cfg)
    out_cfg["codebook"] = list(c.codebook)
    out_cfg["cq_hadamard_rotation"] = True
    out_cfg["heads_present"] = H
    json.dump(out_cfg, open(a.out + "_config.json", "w"), indent=1)
    print(f"config -> {a.out}_config.json")


if __name__ == "__main__":
    main()
