"""Ten-domain tool spec for the Needle 2 grammar benchmark, in two schema arms.

`experiments/llguidance_poc` established the thesis on Needle 1 over 200 examples;
`bench_constrained.py` / `bench_constrained2.py` reproduced it on Needle 2 over 10
queries and showed the speedup is a property of the *schema*, not the mechanism
(loose 1.26x, tight 1.99x). This module carries that 10-query result up to the
Needle-1 harness's n=200, with the loose and tight schemas as explicit arms.

Domain truth and validators are imported from the Needle-1 spec rather than copied:
the tool list, the value regexes and the semantic checks are model-independent, and
the 200 examples were generated against them. Only three things are Needle-2 specific
and live here:

  - `tools_for_prompt()` -- Needle 2 wants JSON-Schema-shaped `parameters`, where
    Needle 1 wanted a flat `{key: {type, description, required}}` dict.
  - `schemas_loose()` / `schemas_tight()` -- the grammar arms.
  - value *types*. Needle 1 emitted every value as a quoted string; Needle 2 emits
    native JSON types (`{"amount":250,...}`, see REVERSE_ENGINEERING_REPORT §11.2),
    so `stars` is an integer here and a string there.

**The prompt is identical across all three arms** (stock, loose, tight) -- it always
declares the natural type and the human description. The arms differ only in whether
the *grammar* additionally carries patterns, enums, bounds, and required-ness. That is
the variable of interest: whether constraining the value region is what buys the
jump-ahead, as opposed to merely "having a grammar".
"""
import json
import pathlib
import sys

_POC = pathlib.Path(__file__).resolve().parents[2] / "experiments" / "llguidance_poc"
if not (_POC / "tools_spec.py").exists():                  # imported, not vendored
    raise RuntimeError(f"needle-1 POC spec not found at {_POC}; it is the source of "
                       "the domain truth, the validators and the 200 examples")
sys.path.insert(0, str(_POC))

import tools_spec as _t1                                    # noqa: E402

CURRENCIES = _t1.CURRENCIES
US_STATES = _t1.US_STATES
DOMAINS = _t1.DOMAINS
score_call = _t1.score_call
exact_match = _t1.exact_match

# The type Needle 2 natively emits for each value, and the tight constraint for it.
# Keys match `tools_spec.TOOLS[domain]["args"]` exactly -- the 200 examples use them.
#
# **Every `pattern` is anchored.** JSON Schema `pattern` is a *search*, not a full
# match, so an unanchored regex constrains a prefix and lets the model write whatever
# it likes after it. Measured, unanchored: dial_phone emitted
# `"number":"8005551234's phone number: 8005551234' -> ..."` and ran to the token
# budget -- 163 passes against stock's 49, i.e. the grammar made it 3.3x *slower* and
# left validity at 10%. Anchoring is the difference between constraining a value and
# constraining its first few characters.
_SPEC = {
    "schedule_event": {
        "date": ("string", {"pattern": r"^20[0-9][0-9]-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$"}),
        "time": ("string", {"pattern": r"^([01][0-9]|2[0-3]):[0-5][0-9]$"}),
    },
    "convert_currency": {
        "amount": ("integer", {"minimum": 0, "maximum": 999999}),
        "from_code": ("string", {"enum": CURRENCIES}),
        "to_code": ("string", {"enum": CURRENCIES}),
    },
    "set_shipping_address": {
        "state": ("string", {"enum": US_STATES}),
        "zip": ("string", {"pattern": r"^[0-9]{5}$"}),        # string: leading zeros
    },
    "rate_product": {"stars": ("integer", {"minimum": 1, "maximum": 5})},
    "set_brightness": {"percent": ("integer", {"minimum": 0, "maximum": 100})},
    "dial_phone": {"number": ("string", {"pattern": r"^[2-9][0-9]{2}-[0-9]{3}-[0-9]{4}$"})},
    "set_color": {"hex": ("string", {"pattern": r"^#[0-9A-Fa-f]{6}$"})},
    "set_thermostat": {
        "temperature": ("integer", {"minimum": 50, "maximum": 90}),
        "unit": ("string", {"enum": ["F", "C"]}),
    },
    "set_waypoint": {
        # `number` with bounds: llguidance emits a decimal grammar, but the bound is
        # not a strong constraint the way an enum is -- this is the domain the Needle-1
        # POC measured at 1.0x, and it is here to keep that case visible.
        "lat": ("number", {"minimum": -90, "maximum": 90}),
        "lon": ("number", {"minimum": -180, "maximum": 180}),
    },
    "set_timer": {
        "hours": ("integer", {"minimum": 0, "maximum": 23}),
        "minutes": ("integer", {"minimum": 0, "maximum": 59}),
        "seconds": ("integer", {"minimum": 0, "maximum": 59}),
    },
}


def _args(domain):
    """(key, description) in the spec's declared order."""
    return [(k, d) for k, _rx, d in _t1.TOOLS[domain]["args"]]


def _tool(domain, *, tight, required=True):
    props, req = {}, []
    for key, desc in _args(domain):
        ty, constraint = _SPEC[domain][key]
        p = {"type": ty, "description": desc}
        if tight:
            p.update(constraint)
            if "enum" in p:
                p.pop("type")            # llguidance: enum carries the type itself
        props[key] = p
        req.append(key)
    return {"name": domain, "description": _t1.TOOLS[domain]["desc"],
            "parameters": {"type": "object", "properties": props,
                           "required": req if required else []}}


def tools_for_prompt():
    """The tool list shown to the model. Identical for every arm -- natural types and
    human descriptions, no patterns/enums/bounds (those are grammar-side only).

    Every argument is declared required here, in all three arms, because filling every
    field *is* the task -- Needle 1's POC declared them required too. Required-ness is
    relaxed on the loose *grammar* only. Declaring them optional in the prompt would
    depress the stock arm as well and would set the tight grammar against its own
    prompt, which is a different experiment than the one being run."""
    return [_tool(d, tight=False, required=True) for d in DOMAINS]


def tools_json():
    return json.dumps(tools_for_prompt(), separators=(",", ":"))


def schemas_loose():
    """Types and descriptions only, nothing required. What a caller who wrote a
    schema but no constraints hands us -- round 1's regime (1.26x)."""
    return [_tool(d, tight=False, required=False) for d in DOMAINS]


def schemas_tight():
    """Patterns, enums, bounds, required-only. Round 2's regime (1.99x)."""
    return [_tool(d, tight=True, required=True) for d in DOMAINS]


def load_examples(limit=None, domains=None):
    """The 200 Needle-1 examples: [(domain, query, expected_args), ...]."""
    out = []
    for d in (domains or DOMAINS):
        rows = json.loads((_POC / "data" / f"{d}.json").read_text())
        out.extend((d, r["query"], r["arguments"]) for r in rows[:limit])
    return out


if __name__ == "__main__":
    ex = load_examples()
    print(f"{len(ex)} examples over {len(DOMAINS)} domains")
    print("\n--- prompt tools (first 300 chars) ---")
    print(tools_json()[:300])
    print("\n--- tight schema, convert_currency ---")
    print(json.dumps(schemas_tight()[1], indent=1))
