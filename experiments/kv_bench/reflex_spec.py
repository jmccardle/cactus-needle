"""The JMFTS reflex surface as needle consumes it: tools rendering + union Lark grammar.

Schema source is `reflex_catalog.json`, copied verbatim from
`jmfts/jmfts-needle/catalog/reflex_surface.py` (15 verbs, ROADMAP §13.2). Nothing here
re-decides the surface; it only renders it two ways:

  * `render_signature_json(...)` — R1d's `signature` rendering (name / 10-word description /
    parameter *names*), the form R2 measured at 662 encoder tokens and the form the
    reflex fine-tune was trained on;
  * `build_union_grammar(...)` — the llguidance grammar over all 15 calls, so the
    jump-forward arm has something to force.

Two properties of the target format matter and are load-bearing here:

  * the training targets are `json.dumps` output (`", "` / `": "`), but the model does NOT
    emit them that way — it normalizes to compact JSON, `{"document":"x"}`, exactly like the
    stock checkpoint. Traced on-device: given the spaced grammar the model's own top choice
    at every separator was `":"`, and forcing the space collapsed every value to `","`.
    **The grammar has to match what the model emits, not what the targets look like**, so
    separators here are compact and the invariant prefix is ` [{"name":"`.
  * every value slot admits the **`<|ask|>` sentinel** (ROADMAP §13.3), including enum
    slots. That is E7's hard requirement — the grammar has to let the model abstain per
    field, or there is no hole to hand off — and it costs one alternative per slot.

Argument emission is an *ordered subset*: required fields (always a contiguous prefix of
schema order, asserted below) are mandatory, optional fields may be skipped, order is
schema order.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOG = os.environ.get("REFLEX_CATALOG", os.path.join(HERE, "reflex_catalog.json"))

ASK = "<|ask|>"
TURN = "<|turn|>"

# Prefix the model emits identically on every reflex call, injected as a forced run.
PREFIX = ' [{"name":"'

with open(CATALOG) as _f:
    ALL = json.load(_f)
NAMES = [t["name"] for t in ALL]
DISPOSITION = {t["name"]: t.get("disposition", "execute") for t in ALL}

# String-content pattern: any JSON-safe string body. Admits `<|ask|>` and `<|turn|>` as
# ordinary text, which is exactly how the tokenizer sees them (stock 8192-piece vocab, no
# reserved sentinel token — that is B2's job, not this one).
_STR = r'[^"\\\x00-\x1f]{1,120}'
_INT = r"[0-9]{1,4}"


def _lit(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _fields(tool):
    return list(tool["parameters"].items())


def _value_rule(tool, key, spec, term_defs):
    """Lark fragment for one value slot, always admitting the ASK sentinel."""
    ask = _lit('"' + ASK + '"')
    if spec.get("enum"):
        alts = [_lit('"' + v + '"') for v in spec["enum"]] + [ask]
        return "(" + " | ".join(alts) + ")"
    t = spec["type"]
    if t == "integer":
        term = ("V_" + tool + "_" + key).upper()
        term_defs.append(f"{term}: /{_INT}/")
        return "(" + term + " | " + ask + ")"
    if t == "boolean":
        return '("true" | "false" | ' + ask + ")"
    term = ("V_" + tool + "_" + key).upper()
    term_defs.append(f"{term}: /{_STR}/")
    return "(" + _lit('"') + " " + term + " " + _lit('"') + ")"


def build_union_grammar(names=None):
    """Union grammar over the reflex surface (or a named subset, for the pruning arm)."""
    tools = [t for t in ALL if names is None or t["name"] in names]
    lines = ["start: " + _lit(PREFIX) + " body",
             "body: " + " | ".join("t_" + t["name"] for t in tools)]
    term_defs = []
    for t in tools:
        name = t["name"]
        fs = _fields(t)
        req = [i for i, (_k, v) in enumerate(fs) if v.get("required")]
        assert not req or req == list(range(len(req))), \
            f"{name}: required fields must be a contiguous prefix of schema order"
        head = _lit(name + '","arguments":{')
        tail = _lit("}}]")

        if not fs:
            lines.append(f"t_{name}: {head} {tail}")
            continue

        # entry_j == '"key": value' for field j; s_j == the suffix from field j onward,
        # each entry preceded by ", " and optional unless the field is required.
        entries = []
        for k, spec in fs:
            entries.append(_lit('"' + k + '":') + " " + _value_rule(name, k, spec, term_defs))

        n = len(fs)
        # s_j: the optional tail from field j onward. Shared by every arm that reaches it.
        # NB: the chain to s_{j+1} sits OUTSIDE the optional bracket. Nested, a skipped
        # field would make every later field unreachable — `{"document": …, "limit": 5}`
        # (usetype omitted) is a real target and must parse.
        first_tail = max(len(req), 1)
        for j in range(first_tail, n):
            rest = f" s_{name}_{j + 1}" if j + 1 < n else ""
            lines.append(f"s_{name}_{j}: [{_lit(',')} {entries[j]}]{rest}")
        suffix = f" s_{name}_{first_tail}" if first_tail < n else ""

        if req:
            body = " ".join([entries[0]] +
                            [_lit(",") + " " + entries[j] for j in range(1, len(req))])
            lines.append(f"t_{name}: {head} {body}{suffix} {tail}")
        else:
            # No required field: any ordered subset, including the empty one. Enumerate
            # which field comes first (it is the only one without a leading ", ").
            arms = []
            for i in range(n):
                rest = f" s_{name}_{i + 1}" if i + 1 < n else ""
                arms.append(f"a_{name}_{i}")
                lines.append(f"a_{name}_{i}: {entries[i]}{rest}")
            lines.append(f"args_{name}: " + " | ".join(arms) + " |")
            lines.append(f"t_{name}: {head} args_{name} {tail}")
    lines.extend(term_defs)
    return "\n".join(lines)


def render_signature(t):
    """R1d `signature`: name, 10-word description, parameter names (values hidden)."""
    return {"name": t["name"],
            "description": " ".join(t["description"].split()[:10]),
            "parameters": {k: {} for k in t["parameters"]}}


def render_signature_json(names=None):
    tools = [t for t in ALL if names is None or t["name"] in names]
    return json.dumps([render_signature(t) for t in tools], separators=(",", ":"))


def prune_tools_json(tools_json, keep, gold=None):
    """Keep `keep` verbs from an already-rendered tools JSON, gold first if given.

    The ToolRAG arm: what does showing fewer verbs actually buy in encoder tokens, and
    therefore in prefill milliseconds. Ordering puts gold first so the arm measures the
    *cost* question with retrieval held at oracle quality — R2 already measured that real
    ranking on this surface is 0.314 recall@1, which is the accuracy half of the answer.
    """
    tools = json.loads(tools_json)
    if gold:
        tools.sort(key=lambda t: 0 if t["name"] == gold else 1)
    return json.dumps(tools[:keep], separators=(",", ":"))


if __name__ == "__main__":
    g = build_union_grammar()
    print(g)
    print(f"\n# {len(ALL)} verbs, grammar {len(g)} chars, "
          f"signature rendering {len(render_signature_json())} chars")
