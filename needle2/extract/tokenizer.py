"""Parser for the Needle 2 tokenizer blob (tensor #404, dtype u8).

Layout:
    u32 vocab_size
    u32 pad_id, eos_id, bos_id, unk_id     (order confirmed by the surfaces:
                                            0='<pad>' 1='</s>' 2='<s>' 3='<unk>')
    u32 flags                              (0x101)
    vocab_size x { f32 score; u8 type; u16 len; char surface[len] }

`type` follows a SentencePiece-like enum. Observed: 0=NORMAL, 1=UNKNOWN,
2=CONTROL, 3=USER_DEFINED, 4=BYTE (the 256 <0xNN> pieces), matching the
loader's "tokenizer byte piece with non-hex payload rejected" check.

Scores are exactly -rank (0, -1, -2, ...), i.e. a BPE merge order expressed
as descending scores, which is the same convention llama.cpp's SPM path uses.
"""
import struct

HEADER = struct.Struct("<6I")

TYPE_NAMES = {0: "NORMAL", 1: "UNKNOWN", 2: "CONTROL", 3: "USER_DEFINED", 4: "BYTE"}
# needle type -> GGUF llama_token_type
GGUF_TYPE = {0: 1, 1: 2, 2: 3, 3: 4, 4: 6}


class Token:
    __slots__ = ("id", "score", "type", "surface")

    def __init__(self, i, score, type_, surface):
        self.id, self.score, self.type, self.surface = i, score, type_, surface

    @property
    def type_name(self):
        return TYPE_NAMES.get(self.type, f"T{self.type}")

    @property
    def is_byte(self):
        s = self.surface
        return (len(s) == 6 and s.startswith(b"<0x") and s.endswith(b">")
                and all(c in b"0123456789ABCDEFabcdef" for c in s[3:5]))

    @property
    def byte_value(self):
        return int(self.surface[3:5], 16) if self.is_byte else None

    def text(self):
        return self.surface.decode("utf-8", errors="replace")

    def __repr__(self):
        return f"<{self.id} {self.type_name} {self.score:+.4f} {self.text()!r}>"


class Tokenizer:
    def __init__(self, vocab_size, pad, eos, bos, unk, flags, tokens):
        self.vocab_size = vocab_size
        self.pad_id, self.eos_id, self.bos_id, self.unk_id = pad, eos, bos, unk
        self.flags = flags
        self.tokens = tokens

    def __len__(self):
        return len(self.tokens)


def parse(blob: bytes) -> Tokenizer:
    vocab, pad, eos, bos, unk, flags = HEADER.unpack_from(blob, 0)
    off = HEADER.size
    tokens = []
    for i in range(vocab):
        if off + 7 > len(blob):
            raise ValueError(f"piece {i} runs past the blob")
        (score,) = struct.unpack_from("<f", blob, off)
        type_ = blob[off + 4]
        (ln,) = struct.unpack_from("<H", blob, off + 5)
        off += 7
        if off + ln > len(blob):
            raise ValueError(f"surface {i} runs past the blob")
        tokens.append(Token(i, score, type_, blob[off:off + ln]))
        off += ln
    if off != len(blob):
        raise ValueError(f"trailing bytes: consumed {off} of {len(blob)}")
    return Tokenizer(vocab, pad, eos, bos, unk, flags, tokens)


if __name__ == "__main__":
    import collections, cact, json, sys
    c = cact.load("needle2.cact")
    tk = parse(c.raw(c.tensors[404]))

    print(f"vocab_size = {tk.vocab_size}  (config vocab = {c.config['vocab']})")
    assert tk.vocab_size == c.config["vocab"], "vocab mismatch"
    print(f"unk={tk.unk_id} bos={tk.bos_id} eos={tk.eos_id} pad={tk.pad_id} "
          f"flags=0x{tk.flags:08x}")
    print(f"parsed {len(tk)} pieces, blob fully consumed\n")

    kinds = collections.Counter(t.type_name for t in tk.tokens)
    print("piece types:", dict(kinds))
    print("byte pieces:", sum(1 for t in tk.tokens if t.is_byte))

    print("\n--- first 24 ---")
    for t in tk.tokens[:24]:
        print("  ", t)
    print("\n--- 3 byte pieces ---")
    for t in [t for t in tk.tokens if t.is_byte][:3]:
        print("  ", t, "-> byte", t.byte_value)
    print("\n--- sample normal pieces ---")
    for t in tk.tokens[300:312]:
        print("  ", t)
    print("\n--- score range ---")
    sc = [t.score for t in tk.tokens]
    print(f"  min={min(sc):.4f} max={max(sc):.4f} zeros={sum(1 for s in sc if s==0)}")

    out = {
        "vocab_size": tk.vocab_size,
        "unk_id": tk.unk_id, "bos_id": tk.bos_id,
        "eos_id": tk.eos_id, "pad_id": tk.pad_id,
        "tokens": [
            {"id": t.id, "piece": t.text(), "score": t.score,
             "type": t.type_name, "gguf_type": GGUF_TYPE.get(t.type, 1)}
            for t in tk.tokens
        ],
    }
    with open("needle2_tokenizer.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\nwrote needle2_tokenizer.json")
