"""
Parser for the Cactus Needle 2 `.cact` container.

Layout recovered from `needle::Cact::load(uint8_t const*, size_t)` in
needle.cpp.o (DWARF-typed, Zig 0.16 / libc++ build):

    0x000  120 bytes   header (magic 0x05E12A83)
    0x078  4*28 bytes  codebook (float32)
    0x0E8  44*N bytes  tensor descriptors
    ...               tensor payloads (referenced by explicit offset/nbytes)

Field order in the header is the on-disk order, which differs from the
in-memory `needle::Config` field order; the mapping below is taken from the
store offsets in the disassembly, not guessed.
"""

import struct
from dataclasses import dataclass, field

MAGIC = 0x05E12A83
HEADER_SIZE = 0x78
DESC_SIZE = 0x2C
CODEBOOK_LEN = 28  # hard-checked: `cmp $0x1c,%eax; jne fail`

# on-disk header word order -> Config field name
HEADER_FIELDS = [
    "magic", "num_tensors", "codebook_len", "kv_window_train", "kv_bits_train",
    "vocab", "d_model", "num_heads", "num_kv_heads", "num_layers", "head_dim",
    "max_seq_len", "hada_n", "mhc_lanes", "engram_slots", "engram_sub_dim",
    "num_engram_tables", "engram_conv_taps", "engram_conv_dilation",
    "num_engram_orders", "engram_orders0", "engram_orders1", "engram_orders2",
    "engram_orders3", "num_engram_sites", "engram_sites0", "engram_sites1",
    "engram_sites2", "engram_sites3",
]  # followed by float rope_theta at 0x74

# dtype tag -> (name, offset-alignment mask enforced by the loader)
DTYPES = {
    1: ("f16",  1),   # 2-byte aligned
    2: ("f32",  3),   # 4-byte aligned
    3: ("cq",   1),   # quantized; .group must equal engine group_size
    4: ("u8",   0),   # raw bytes, unaligned
}


@dataclass
class Tensor:
    index: int
    dtype: int
    ndim: int
    shape: tuple
    offset: int
    nbytes: int
    group: int
    bits: int

    @property
    def dtype_name(self):
        return DTYPES.get(self.dtype, (f"dtype{self.dtype}", None))[0]

    @property
    def numel(self):
        n = 1
        for d in self.shape[: self.ndim]:
            n *= d
        return n

    def __repr__(self):
        s = "x".join(str(d) for d in self.shape[: self.ndim])
        return (f"#{self.index:<4d} {self.dtype_name:>4s} b{self.bits:<2d} "
                f"g{self.group:<4d} [{s:>16s}] @0x{self.offset:08x} "
                f"{self.nbytes:>9d}B")


@dataclass
class Cact:
    config: dict
    codebook: list
    tensors: list = field(default_factory=list)
    blob: bytes = b""

    def raw(self, t: Tensor) -> bytes:
        return self.blob[t.offset:t.offset + t.nbytes]


def load(path_or_bytes):
    if isinstance(path_or_bytes, (str, bytes)) and not isinstance(path_or_bytes, bytearray):
        if isinstance(path_or_bytes, str):
            with open(path_or_bytes, "rb") as f:
                blob = f.read()
        else:
            blob = path_or_bytes
    else:
        blob = bytes(path_or_bytes)

    if len(blob) < HEADER_SIZE:
        raise ValueError("blob shorter than header")

    words = struct.unpack_from("<29I", blob, 0)
    if words[0] != MAGIC:
        raise ValueError(f"bad magic 0x{words[0]:08x}, expected 0x{MAGIC:08x}")

    cfg = dict(zip(HEADER_FIELDS, words))
    cfg["rope_theta"] = struct.unpack_from("<f", blob, 0x74)[0]

    if cfg["codebook_len"] != CODEBOOK_LEN:
        raise ValueError(f"codebook_len {cfg['codebook_len']} != {CODEBOOK_LEN}")
    if cfg["head_dim"] not in (64, 128):
        raise ValueError(f"head_dim {cfg['head_dim']} not in (64,128)")

    cb_off = HEADER_SIZE
    codebook = list(struct.unpack_from(f"<{CODEBOOK_LEN}f", blob, cb_off))

    tbl = cb_off + CODEBOOK_LEN * 4
    tensors = []
    for i in range(cfg["num_tensors"]):
        base = tbl + i * DESC_SIZE
        dtype, ndim = blob[base], blob[base + 1]
        shape = struct.unpack_from("<4I", blob, base + 4)
        offset, nbytes = struct.unpack_from("<QQ", blob, base + 0x14)
        group, bits = struct.unpack_from("<2I", blob, base + 0x24)
        t = Tensor(i, dtype, ndim, shape, offset, nbytes, group, bits)

        # loader's own bounds + alignment validation, replicated
        if offset > len(blob) or nbytes > len(blob) - offset:
            raise ValueError(f"tensor {i} payload out of bounds")
        mask = DTYPES.get(dtype, (None, 1))[1]
        if mask and (offset & mask):
            raise ValueError(f"tensor {i} misaligned offset for {t.dtype_name}")
        tensors.append(t)

    return Cact(config=cfg, codebook=codebook, tensors=tensors, blob=blob)


if __name__ == "__main__":
    import sys, collections
    c = load(sys.argv[1] if len(sys.argv) > 1 else "needle_weights.cact")

    print("=== config ===")
    for k, v in c.config.items():
        print(f"  {k:24s} {v}")

    print("\n=== codebook (28 floats) ===")
    for i in range(0, CODEBOOK_LEN, 7):
        print("  " + "  ".join(f"{v:+.6f}" for v in c.codebook[i:i + 7]))

    print(f"\n=== {len(c.tensors)} tensors ===")
    kinds = collections.Counter()
    total = 0
    for t in c.tensors:
        kinds[(t.dtype_name, t.bits, t.group)] += 1
        total += t.nbytes
    for k, n in sorted(kinds.items(), key=lambda x: -x[1]):
        print(f"  {str(k):32s} x{n}")
    print(f"  payload total: {total/1e6:.2f} MB of {len(c.blob)/1e6:.2f} MB blob")

    print("\n=== first 40 ===")
    for t in c.tensors[:40]:
        print("  " + repr(t))
    print("\n=== last 20 ===")
    for t in c.tensors[-20:]:
        print("  " + repr(t))
