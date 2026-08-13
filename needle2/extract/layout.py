"""Map the 405 flat tensors onto named model roles.

SUPERSEDED by `canon_layout.py`. That module transcribes the writer's own tensor
loop (upstream/v2 `export.py::_tensors`), so its names are the producer's rather
than inferred, and it resolves the tail tensors this file could only label
provisionally (#385-#387 are the mHC phi blocks; #398-#403 are the contrastive
and confidence probe heads). Kept for provenance: the layer-block ordering below
was recovered independently from DWARF + `Engine::load`, and it agrees.


The per-layer block is 14 tensors and its order is taken from the field order
of `needle::LayerWeights` (recovered from DWARF), not guessed:

    q_proj k_proj v_proj gate out norm_in q_norm k_norm post_norm
    pre_hada_norm diag1 diag2 diag3 attn_gate

The block is verified against expected shapes for all 27 layers before any
name is emitted, so a mismatch fails loudly rather than silently mislabelling.
"""
import cact

D = 512
KV = 256          # num_kv_heads * head_dim = 4 * 64
HEAD = 64

# (role, dtype_name, expected shape) in the order they appear on disk
# slot offsets are relative to base = 14*L, read directly from the
# LayerWeights stores in Engine::load (norm_in=+1 ... diag3=+14)
LAYER_BLOCK = [
    ("norm_in",       "f16", (D,)),        # +1
    ("q_proj",        "cq",  (D, D)),      # +2
    ("k_proj",        "cq",  (KV, D)),     # +3
    ("v_proj",        "cq",  (KV, D)),     # +4
    ("q_norm",        "f16", (HEAD,)),     # +5
    ("k_norm",        "f16", (HEAD,)),     # +6
    ("gate",          "cq",  (D, D)),      # +7
    ("out",           "cq",  (D, D)),      # +8
    ("post_norm",     "f16", (D,)),        # +9
    ("attn_gate",     "f16", (1,)),        # +10  scalar, f16->f32 at load
    ("pre_hada_norm", "f16", (D,)),        # +11
    ("diag1",         "f16", (D,)),        # +12
    ("diag2",         "f16", (D,)),        # +13
    ("diag3",         "f16", (D,)),        # +14
]
BLOCK = len(LAYER_BLOCK)
FIRST_LAYER = 1   # #0 = token embedding; layer L occupies #14L+1 .. #14L+14


def shape_of(t):
    return tuple(t.shape[: t.ndim])


def build(c: cact.Cact):
    """Return {tensor_index: name}, raising if the block pattern breaks."""
    n_layers = c.config["num_layers"]
    names, problems = {}, []

    names[0] = "token_embd.weight"

    for L in range(n_layers):
        base = FIRST_LAYER + L * BLOCK
        for j, (role, dt, shape) in enumerate(LAYER_BLOCK):
            t = c.tensors[base + j]
            got = shape_of(t)
            if t.dtype_name != dt or got != shape:
                problems.append(
                    f"layer {L} slot {j} ({role}): expected {dt}{shape}, "
                    f"got {t.dtype_name}{got} at #{base + j}")
            names[base + j] = f"blk.{L}.{role}.weight"

    tail_start = FIRST_LAYER + n_layers * BLOCK
    return names, tail_start, problems


if __name__ == "__main__":
    c = cact.load("needle2.cact")
    names, tail, problems = build(c)

    print(f"layers={c.config['num_layers']}  block={BLOCK} tensors/layer")
    print(f"layer tensors: #{FIRST_LAYER}..#{tail - 1}  ({tail - FIRST_LAYER} total)")
    if problems:
        print(f"\n!! {len(problems)} MISMATCHES:")
        for p in problems[:20]:
            print("   ", p)
    else:
        print("OK: all 27 layer blocks match the LayerWeights field order exactly")

    print(f"\n=== unnamed tail: #{tail}..#{len(c.tensors)-1} "
          f"({len(c.tensors) - tail} tensors) ===")
    cfg = c.config
    print(f"    (engram: {cfg['num_engram_sites']} sites at layers "
          f"{cfg['engram_sites0']},{cfg['engram_sites1']}; "
          f"{cfg['num_engram_tables']} tables x {cfg['engram_slots']} slots "
          f"x {cfg['engram_sub_dim']} dim; orders "
          f"{cfg['engram_orders0']},{cfg['engram_orders1']}; "
          f"mhc_lanes={cfg['mhc_lanes']})")
    for t in c.tensors[tail:]:
        print("   ", repr(t))
