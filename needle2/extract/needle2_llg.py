"""Grammar-constrained decoding for Needle 2, driven off the extracted weights.

Same thesis as `experiments/llguidance_poc` did for Needle 1, but against the
decoder-only v2 architecture and the tokenizer recovered from the `.cact` blob:
mask logits with an llguidance matcher over the tool JSON Schema, and inject
grammar-forced token runs in a single pass (jump-forward).

The shipped binary already constrains, but differently: it samples freely, feeds
the emitted *characters* to a schema `Matcher`, and on rejection calls
`stream_rewind_to` to back the KV stream up and try another rollout. That costs a
re-forward per rejection. Token-level masking never emits an invalid token in the
first place, so it pays nothing for rejections and gets jump-forward on top.
"""
import copy
import json

import numpy as np

from llguidance import LLTokenizer, TokenizerWrapper, LLMatcher
from llguidance.numpy import allocate_token_bitmask, fill_next_token_bitmask

TK_UNKNOWN, TK_CONTROL, TK_BYTE = 1, 2, 4
PAD_ID, EOS_ID, BOS_ID, UNK_ID = 0, 1, 2, 3
TOOL_CALL_START_ID, TOOL_CALL_END_ID = 10, 11


def token_bytes(tok, i):
    t = tok.types[i]
    if t in (TK_CONTROL, TK_UNKNOWN):
        return b""
    if t == TK_BYTE:
        return bytes([int(tok.pieces[i][3:5], 16)])
    return tok.pieces[i].replace("▁", " ").encode("utf-8")


class _Gtok:
    """The byte-per-token vocab + encoder that TokenizerWrapper expects."""

    def __init__(self, tok):
        self.eos_token_id = EOS_ID
        self.bos_token_id = None
        self.tokens = [token_bytes(tok, i) for i in range(len(tok.pieces))]
        self.special_token_ids = [PAD_ID, EOS_ID, BOS_ID, UNK_ID]
        # forced runs must tokenize the way the model continues a stream: no dummy prefix
        self._enc = copy.copy(tok)
        self._enc.add_dummy = False

    def __call__(self, s):
        if isinstance(s, bytes):
            s = s.decode("utf-8", errors="ignore")
        return self._enc.encode(s)


def tool_call_schema(tools):
    """JSON Schema for the payload between <tool_call> and </tool_call>.

    Needle emits a single-element array of {name, arguments}. Restricting `name`
    to a const per branch is what makes the arguments schema unambiguous.
    """
    branches = []
    for t in tools:
        p = t.get("parameters", {}) or {}
        branches.append({
            "type": "object",
            "properties": {"name": {"const": t["name"]},
                           "arguments": {"type": "object",
                                         "properties": p.get("properties", {}),
                                         "required": p.get("required", []),
                                         "additionalProperties": False}},
            "required": ["name", "arguments"],
            "additionalProperties": False,
        })
    return {"type": "array", "minItems": 1, "maxItems": 1,
            "items": {"anyOf": branches} if len(branches) > 1 else branches[0]}


class Needle2LLG:
    def __init__(self, tok, vocab_size, tools):
        self.tok = tok
        self.V = vocab_size
        self.lltok = LLTokenizer(TokenizerWrapper(_Gtok(tok)))
        schema = tool_call_schema(tools)
        self.grammar = LLMatcher.grammar_from_json_schema(
            json.dumps(schema), defaults={"whitespace_flexible": False})
        warn = LLMatcher.validate_grammar(self.grammar, self.lltok)
        if warn:
            raise RuntimeError("grammar invalid: " + warn)
        self.schema = schema

    def new_matcher(self):
        return LLMatcher(self.lltok, self.grammar)

    def mask(self, m, bitmask=None):
        """Return a boolean allow-mask over the vocab for the matcher's next token."""
        bm = allocate_token_bitmask(1, self.lltok.vocab_size) if bitmask is None else bitmask
        fill_next_token_bitmask(m, bm, 0)
        bits = np.unpackbits(bm.view(np.uint8), bitorder="little")
        return bits[: self.V].astype(bool)

    def forced(self, m):
        """Grammar-forced token run (jump-forward), if any."""
        try:
            return list(m.compute_ff_tokens())
        except Exception:
            return []
