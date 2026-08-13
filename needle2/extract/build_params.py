"""Rebuild the flax param pytree that upstream/v2 `decode.py` expects, from the
tensors extracted out of the shipped `.cact` container.

Every mapping here is the exact inverse of `export.py::_tensors`, including the
`.T` the writer applies to Dense kernels and the transpose+reshape it applies to
the mHC phi blocks. Nothing is guessed.
"""
import struct

import numpy as np

import cact
import canon_layout as cl
import cq


def load_container(path="../needle"):
    b = open(path, "rb").read()
    off = b.find(struct.pack("<I", cact.MAGIC))
    if off < 0:
        raise SystemExit(f"no cact magic in {path}")
    return cact.load(b[off:])


def decode_all(c):
    """index -> float32 array (or raw bytes for the tokenizer)."""
    through = 1 + c.config["num_layers"] * 14 + 6 + 3 + c.config["num_engram_sites"] * 4 + 1
    H = cl.head_count(c.config["num_tensors"], through)
    names = cl.canon_names(c.config, H)
    out = {}
    for i, name, _dt, _sh in names:
        t = c.tensors[i]
        out[name] = c.raw(t) if t.dtype == 4 else cq.decode_any(t, c.raw(t), c.codebook)
    return out, names


def build(c=None, path="../needle"):
    c = c or load_container(path)
    T, _names = decode_all(c)
    cfg = c.config
    L, D = cfg["num_layers"], cfg["d_model"]
    lanes = cfg["mhc_lanes"]
    nC = lanes * D

    def stack(slot):
        return np.stack([T[f"layer{i:02d}.{slot}"] for i in range(L)])

    def stackT(slot):
        # exported as [out, in]; flax Dense kernel is [in, out]
        return np.stack([T[f"layer{i:02d}.{slot}"].T for i in range(L)])

    block = {
        "ZCRMSNorm_0": {"scale": stack("norm_in")},
        "post_attn_norm": {"scale": stack("post_norm")},
        "pre_hada_norm": {"scale": stack("pre_hada")},
        "attn_gate": stack("attn_gate").reshape(L),
        "self_attn": {
            "q_proj": {"kernel": stackT("q_proj")},
            "k_proj": {"kernel": stackT("k_proj")},
            "v_proj": {"kernel": stackT("v_proj")},
            "out_proj": {"kernel": stackT("out_proj")},
            "gate_proj": {"kernel": stackT("gate_proj")},
            "q_norm": {"scale": stack("q_norm")},
            "k_norm": {"scale": stack("k_norm")},
        },
        "hadamard_mlp": {"d1": stack("d1"), "d2": stack("d2"), "d3": stack("d3")},
    }

    stackp = {
        "layers": {"block": block},
        "final_norm": {"scale": T["final_norm"]},
        "mhc_a_pre": T["mhc_a_pre"], "mhc_a_post": T["mhc_a_post"],
        "mhc_a_res": T["mhc_a_res"], "mhc_b_pre": T["mhc_b_pre"],
        "mhc_b_post": T["mhc_b_post"], "mhc_b_res": T["mhc_b_res"],
        # writer did phi.transpose(0,2,1).reshape(L*lane, nC); invert it
        "mhc_phi_pre": T["mhc_phi_pre"].reshape(L, lanes, nC).transpose(0, 2, 1),
        "mhc_phi_post": T["mhc_phi_post"].reshape(L, lanes, nC).transpose(0, 2, 1),
        "mhc_phi_res": T["mhc_phi_res"].reshape(L, lanes * lanes, nC).transpose(0, 2, 1),
    }

    params = {"embedding": {"embedding": T["embedding"]}, "stack": stackp}

    tables, slots, sub = cfg["num_engram_tables"], cfg["engram_slots"], cfg["engram_sub_dim"]
    for s in range(cfg["num_engram_sites"]):
        params[f"engrams_{s}"] = {
            "embedding": T[f"engram{s}.tables"].reshape(tables, slots, sub),
            "key_proj": {"kernel": T[f"engram{s}.key_proj"].T},
            "value_proj": {"kernel": T[f"engram{s}.value_proj"].T},
            "taps": T[f"engram{s}.taps"],
        }

    manifest = np.asarray(T["heads.manifest"]).astype(int).tolist()
    head_name = {1: "contrastive_head", 2: "confidence_head"}
    for h, code in enumerate(manifest):
        params[head_name.get(code, f"head{h}")] = {
            "probes": T[f"head{h}.probes"],
            "proj": {"kernel": T[f"head{h}.proj"].T, "bias": T[f"head{h}.bias"]},
        }

    return params, cfg, T


def make_config(cfg):
    """A v2 TransformerConfig populated from the shipped header."""
    from needle.model.architecture import TransformerConfig
    return TransformerConfig(
        vocab_size=cfg["vocab"], d_model=cfg["d_model"], num_heads=cfg["num_heads"],
        num_kv_heads=cfg["num_kv_heads"], num_layers=cfg["num_layers"],
        max_seq_len=cfg["max_seq_len"], rope_theta=cfg["rope_theta"],
        mhc_lanes=cfg["mhc_lanes"], engram_slots=cfg["engram_slots"],
        engram_orders=tuple(cfg[f"engram_orders{i}"] for i in range(cfg["num_engram_orders"])),
        engram_layers=tuple(cfg[f"engram_sites{i}"] for i in range(cfg["num_engram_sites"])),
    )


if __name__ == "__main__":
    params, cfg, T = build()
    print(f"rebuilt param tree from {cfg['num_tensors']} tensors\n")

    def walk(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, pre + k + ".")
            else:
                print(f"  {pre + k:<46s} {str(np.asarray(v).shape):>22s} "
                      f"std={np.asarray(v).std():.4f}")
    walk(params)
