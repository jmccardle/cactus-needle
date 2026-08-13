"""Authoritative tensor->name mapping, derived from upstream/v2 `export.py::_tensors`.

This supersedes the reverse-engineered `layout.py`. It is not a guess: it is a
transcription of the loop that *emitted* the shipped directory, so the names,
the order, and the expected shapes all come from the producer side.

Notably it resolves the two things layout.py could only label provisionally:
  - the 3 CQ tensors after the 6 fp16 mHC blocks are mhc_phi_{pre,post,res},
    stored transposed to (L*lanes, lanes*d_model)
  - the tail heads are `contrastive_head` and `confidence_head` (not the
    "tool_embed"/"confidence" names guessed from the disassembly), preceded by
    a `heads.manifest` whose f16 codes are 1=contrastive, 2=confidence.
"""

LAYER_SLOTS = ("norm_in", "q_proj", "k_proj", "v_proj", "q_norm", "k_norm",
               "gate_proj", "out_proj", "post_norm", "attn_gate", "pre_hada",
               "d1", "d2", "d3")

MHC_FP16 = ("mhc_a_pre", "mhc_a_post", "mhc_a_res",
            "mhc_b_pre", "mhc_b_post", "mhc_b_res")
MHC_CQ = ("mhc_phi_pre", "mhc_phi_post", "mhc_phi_res")

ENGRAM_SLOTS = ("tables", "key_proj", "value_proj", "taps")
HEAD_CODES = {1: "contrastive_head", 2: "confidence_head"}
HEAD_SLOTS = ("probes", "proj", "bias")

FP16, FP32, CQ, RAW = 1, 2, 3, 4


def canon_names(cfg, num_heads_present=2):
    """Return [(index, name, expected_dtype)] for the whole directory."""
    D = cfg["d_model"]
    L = cfg["num_layers"]
    lanes = cfg["mhc_lanes"]
    slots = cfg["engram_slots"]
    sub = cfg["engram_sub_dim"]
    tables = cfg["num_engram_tables"]
    sites = cfg["num_engram_sites"]
    kv = cfg["num_kv_heads"] * cfg["head_dim"]

    out = [("embedding", CQ, (cfg["vocab"], D))]
    cq_slots = {"q_proj", "k_proj", "v_proj", "gate_proj", "out_proj"}
    shapes = {"norm_in": (D,), "q_proj": (D, D), "k_proj": (kv, D), "v_proj": (kv, D),
              "q_norm": (cfg["head_dim"],), "k_norm": (cfg["head_dim"],),
              "gate_proj": (D, D), "out_proj": (D, D), "post_norm": (D,),
              "attn_gate": (1,), "pre_hada": (D,), "d1": (D,), "d2": (D,), "d3": (D,)}
    for i in range(L):
        for s in LAYER_SLOTS:
            out.append((f"layer{i:02d}.{s}", CQ if s in cq_slots else FP16, shapes[s]))

    mhc_shapes = {"mhc_a_pre": (L,), "mhc_a_post": (L,), "mhc_a_res": (L,),
                  "mhc_b_pre": (L, lanes), "mhc_b_post": (L, lanes),
                  "mhc_b_res": (L, lanes, lanes)}
    for n in MHC_FP16:
        out.append((n, FP16, mhc_shapes[n]))
    nC = lanes * D
    for n in MHC_CQ:
        rows = L * (lanes * lanes if n == "mhc_phi_res" else lanes)
        out.append((n, CQ, (rows, nC)))

    for s in range(sites):
        out += [(f"engram{s}.tables", CQ, (tables * slots, sub)),
                (f"engram{s}.key_proj", CQ, (D, D)),
                (f"engram{s}.value_proj", CQ, (D, D)),
                (f"engram{s}.taps", FP16, (cfg["engram_conv_taps"], D))]

    out.append(("final_norm", FP16, (D,)))

    if num_heads_present:
        out.append(("heads.manifest", FP16, (num_heads_present,)))
        for h in range(num_heads_present):
            for s in HEAD_SLOTS:
                out.append((f"head{h}.{s}", FP16, None))

    out.append(("tokenizer", RAW, None))
    return [(i, n, d, sh) for i, (n, d, sh) in enumerate(out)]


def head_count(num_tensors, through_final_norm):
    """Per the format docstring: extra = total - through_final_norm - tokenizer."""
    extra = num_tensors - through_final_norm - 1
    if extra <= 0:
        return 0
    assert (extra - 1) % 3 == 0, f"bad head tail: extra={extra}"
    return (extra - 1) // 3
